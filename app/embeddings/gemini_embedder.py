"""Gemini embeddings via the google-genai SDK.

gemini-embedding-2 does NOT accept `task_type`; the task is written into the prompt text:
    queries   : "task: search result | query: <text>"
    documents : "title: <title or none> | text: <text>"
(see https://ai.google.dev/gemini-api/docs/embeddings). Vectors are truncated with
`output_dimensionality`, so we L2-normalise them ourselves.
"""
import logging
import math
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
from typing import Optional

import httpx

from app.config.settings import Settings, get_settings

log = logging.getLogger(__name__)
EMBEDDING_HTTP_TIMEOUT_MS = 10_000
EMBEDDING_MAX_ATTEMPTS = 2
MAX_RETRY_AFTER_SECONDS = 30
# Interactive query path (see the QUERY_EMBED_* settings): a retry without a Retry-After waits this long, no attempt
# starts with less than QUERY_MIN_ATTEMPT_S of the budget left, and at most QUERY_WORKERS embeddings run at once.
QUERY_RETRY_BACKOFF_S = 0.5
QUERY_MIN_ATTEMPT_S = 0.25
QUERY_WORKERS = 4


class EmbeddingError(RuntimeError):
    pass


class EmbeddingTimeoutError(EmbeddingError):
    """A query embedding did not finish within its time budget."""


class EmbeddingUnavailableError(EmbeddingError):
    """Query embeddings are paused after a recent failure; the caller should use keyword retrieval."""


class EmbeddingQuotaError(EmbeddingError):
    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class EmbeddingRateLimitError(EmbeddingError):
    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


def _is_daily_quota_error(exc: Exception) -> bool:
    details = getattr(exc, "details", None)
    try:
        detail_text = json.dumps(details, default=str)
    except (TypeError, ValueError):
        detail_text = str(details)
    text = " ".join(
        (
            str(getattr(exc, "status", "")),
            str(getattr(exc, "message", "")),
            detail_text,
        )
    ).casefold()
    return any(
        marker in text
        for marker in ("perday", "per_day", "per-day", "per day", "daily quota")
    )


def _retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw = headers.get("Retry-After")
    if raw is None:
        return None
    try:
        seconds = float(raw)
    except (TypeError, ValueError):
        try:
            retry_at = parsedate_to_datetime(str(raw))
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            seconds = (retry_at - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return None
    return min(max(seconds, 0.0), MAX_RETRY_AFTER_SECONDS)


def format_query(text: str) -> str:
    return f"task: search result | query: {text}"


def format_document(text: str, title: Optional[str] = None) -> str:
    return f"title: {title or 'none'} | text: {text}"


def l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm > 0 else vec


class GeminiEmbedder:
    def __init__(self, settings: Settings | None = None, client=None):
        self.settings = settings or get_settings()
        self.model = self.settings.embedding_model
        self.dimensions = self.settings.embedding_dimensions
        self._client = client
        self._last_call = 0.0
        # Request accounting so callers can report real Gemini usage (incl. any fallback cost).
        self.stats = {"requests": 0, "inputs_embedded": 0, "fallback_batches": 0, "fallback_requests": 0}
        # Repeated questions ("what is a friend function") reuse their vector instead of spending one Gemini
        # request (and one item of the daily quota) per search. Bounded LRU, process memory only.
        self._query_cache: OrderedDict[str, list[float]] = OrderedDict()
        self._query_cache_lock = threading.Lock()
        self.query_cache_hits = 0
        # Interactive query path: worker threads that enforce the wall-clock budget, and the pause after a failure.
        self._client_lock = threading.Lock()
        self._query_lock = threading.Lock()
        self._query_pool: Optional[ThreadPoolExecutor] = None
        self._query_paused_until = 0.0
        self.query_fallbacks = 0

    # -- plumbing ------------------------------------------------
    @property
    def client(self):
        if self._client is None:
            if not self.settings.gemini_api_key:
                raise EmbeddingError("GEMINI_API_KEY is not set")
            with self._client_lock:          # concurrent searches must not build two clients
                if self._client is None:
                    from google import genai
                    from google.genai import types

                    self._client = genai.Client(
                        api_key=self.settings.gemini_api_key,
                        http_options=types.HttpOptions(
                            timeout=EMBEDDING_HTTP_TIMEOUT_MS,
                            retry_options=types.HttpRetryOptions(attempts=1),
                        ),
                    )
        return self._client

    def close(self) -> None:
        with self._query_lock:
            pool, self._query_pool = self._query_pool, None
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
        if self._client is not None:
            close = getattr(self._client, "close", None)
            if callable(close):
                close()
            self._client = None

    @property
    def meta(self) -> dict:
        return {"embedding_model": self.model, "embedding_dimensions": self.dimensions}

    def _pace(self) -> None:
        wait = self.settings.embed_min_interval_s - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()

    def _call(
        self, contents: list[str], max_retries: int = EMBEDDING_MAX_ATTEMPTS, *,
        deadline: Optional[float] = None, attempt_timeout_s: Optional[float] = None,
        max_retry_wait: float = MAX_RETRY_AFTER_SECONDS, backoff_s: Optional[float] = None, pace: bool = True,
    ) -> list[list[float]]:
        """Embed `contents` with bounded retries.

        The defaults are the ingestion policy: paced requests, the client's 10 s timeout, Retry-After honoured up
        to 30 s. The interactive query path passes a `deadline` (time.monotonic()): every attempt's HTTP timeout is
        cut to the time left, and a retry is skipped, not waited for, when its delay exceeds `max_retry_wait` or
        would leave less than QUERY_MIN_ATTEMPT_S before the deadline."""
        from google.genai import errors, types
        cfg = types.EmbedContentConfig(output_dimensionality=self.dimensions)
        # One Content per input. For multimodal embedding models (gemini-embedding-2) the SDK
        # merges a list of bare strings into ONE Content with many parts, which the API embeds
        # as a single item (1 vector for N inputs). Explicit Contents stay separate requests.
        payload = [types.Content(parts=[types.Part(text=text)]) for text in contents]

        def may_wait(delay: float) -> bool:
            if delay > max_retry_wait:
                return False
            return deadline is None or time.monotonic() + delay + QUERY_MIN_ATTEMPT_S <= deadline

        for attempt in range(max_retries):
            if pace:
                self._pace()
            if deadline is not None:
                left = deadline - time.monotonic()
                if left < QUERY_MIN_ATTEMPT_S:
                    raise EmbeddingTimeoutError("Query embedding time budget exhausted.")
                timeout_s = min(attempt_timeout_s or left, left)
                cfg = types.EmbedContentConfig(output_dimensionality=self.dimensions,
                                               http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))
            try:
                self.stats["requests"] += 1
                resp = self.client.models.embed_content(model=self.model, contents=payload, config=cfg)
                vectors = []
                for e in resp.embeddings or []:
                    if getattr(e, "values", None) is None:
                        raise EmbeddingError("Gemini returned an embedding without values.")
                    vectors.append(list(e.values))
                return vectors
            except errors.APIError as exc:
                code = getattr(exc, "code", None)
                retry_after = _retry_after_seconds(exc)
                if code == 429 and _is_daily_quota_error(exc):
                    raise EmbeddingQuotaError(
                        "Gemini daily embedding quota is exhausted.",
                        retry_after=retry_after,
                    ) from exc
                retryable = code in (429, 500, 502, 503, 504)
                if not retryable:
                    raise EmbeddingError(
                        f"Gemini API request failed (HTTP {code})."
                    ) from exc
                delay = retry_after if retry_after is not None else (
                    backoff_s if backoff_s is not None else min(2 ** attempt, 2))
                if attempt == max_retries - 1 or not may_wait(delay):
                    if code == 429:
                        raise EmbeddingRateLimitError(
                            "Gemini rate limit persisted after bounded retries.",
                            retry_after=retry_after,
                        ) from exc
                    raise EmbeddingError(
                        f"Gemini API request failed after bounded retries (HTTP {code})."
                    ) from exc
                log.warning(
                    "Gemini API status %s; retrying in %ss (attempt %d/%d)",
                    code,
                    delay,
                    attempt + 1,
                    max_retries,
                )
                time.sleep(delay)
            except httpx.TransportError as exc:      # includes httpx timeouts
                delay = backoff_s if backoff_s is not None else min(2 ** attempt, 2)
                if attempt == max_retries - 1 or not may_wait(delay):
                    if deadline is not None and isinstance(exc, httpx.TimeoutException):
                        raise EmbeddingTimeoutError("Gemini query embedding timed out.") from exc
                    raise EmbeddingError(
                        "Gemini transport failed after bounded retries."
                    ) from exc
                log.warning(
                    "Gemini transport failure; retrying in %ss (attempt %d/%d)",
                    delay,
                    attempt + 1,
                    max_retries,
                )
                time.sleep(delay)
        raise EmbeddingError("Exhausted retries")

    def _validate(self, vec: list[float]) -> list[float]:
        if len(vec) != self.dimensions:
            raise EmbeddingError(
                f"Got {len(vec)}-dim vector, expected {self.dimensions}. "
                "Check EMBEDDING_DIMENSIONS and your Atlas index.")
        return l2_normalize(vec)

    def _embed_formatted(self, inputs: list[str]) -> list[list[float]]:
        vectors = self._call(inputs)
        if len(vectors) != len(inputs):
            # Incomplete/aggregated response: fall back to 1-by-1, and report the extra quota cost.
            self.stats["fallback_batches"] += 1
            self.stats["fallback_requests"] += len(inputs)
            log.warning("Batch returned %d vectors for %d inputs; embedding individually "
                        "(%d extra Gemini requests).", len(vectors), len(inputs), len(inputs))
            vectors = []
            for item in inputs:
                single = self._call([item])
                if len(single) != 1:
                    raise EmbeddingError("Unexpected embedding count for single input")
                vectors.append(single[0])
        self.stats["inputs_embedded"] += len(inputs)
        return [self._validate(v) for v in vectors]

    # -- interactive query path ----------------------------------
    def _query_vector(self, formatted: str, deadline: float) -> list[float]:
        """One query embedding under the interactive policy (runs in a query worker thread). Unpaced: pacing keeps
        ingestion batches under the per-minute token quota, and one query is a few dozen tokens."""
        s = self.settings
        vectors = self._call([formatted], s.query_embed_max_attempts, deadline=deadline,
                             attempt_timeout_s=s.query_embed_timeout_s,
                             max_retry_wait=s.query_embed_max_retry_wait_s, backoff_s=QUERY_RETRY_BACKOFF_S,
                             pace=False)
        if len(vectors) != 1:
            raise EmbeddingError(f"Gemini returned {len(vectors)} vectors for one query.")
        vector = self._validate(vectors[0])
        if not all(math.isfinite(x) for x in vector):
            raise EmbeddingError("Gemini returned a query vector with non-finite values.")
        self.stats["inputs_embedded"] += 1
        return vector

    def _pause_queries(self, exc: BaseException) -> None:
        """After a failure, later searches skip Gemini for QUERY_EMBED_COOLDOWN_S, or the server's Retry-After if
        longer, so each of them falls back to keyword retrieval at once."""
        seconds = self.settings.query_embed_cooldown_s
        if seconds <= 0:
            return
        seconds = max(seconds, getattr(exc, "retry_after", None) or 0.0)
        with self._query_lock:
            until = time.monotonic() + seconds
            if until > self._query_paused_until:
                self._query_paused_until = until
                log.warning("Query embeddings paused for %.0fs after %s; searches use keyword retrieval.",
                            seconds, type(exc).__name__)

    def _embed_query_remote(self, formatted: str) -> list[float]:
        """Embed one formatted query within QUERY_EMBED_BUDGET_S of wall-clock time.

        The call runs in a worker thread, so the budget also bounds what an HTTP timeout cannot: client start-up
        and a slowly trickling response (httpx timeouts apply per connect/read/write phase). A worker that outlives
        the budget finishes on its own, within its clipped HTTP timeouts; its result is discarded."""
        s = self.settings
        with self._query_lock:
            if time.monotonic() < self._query_paused_until:
                self.query_fallbacks += 1
                raise EmbeddingUnavailableError("Query embeddings are paused after a recent Gemini failure.")
            if self._query_pool is None:
                self._query_pool = ThreadPoolExecutor(max_workers=QUERY_WORKERS, thread_name_prefix="gemini-query")
            pool = self._query_pool
        deadline = time.monotonic() + s.query_embed_budget_s
        future = pool.submit(self._query_vector, formatted, deadline)
        try:
            return future.result(timeout=max(0.0, deadline - time.monotonic()))
        except FutureTimeout:
            future.cancel()
            error: BaseException = EmbeddingTimeoutError("Query embedding exceeded its time budget.")
        except EmbeddingError as exc:
            error = exc
        except Exception as exc:  # noqa: BLE001 - e.g. a malformed SDK response; never surfaces as a 500
            error = EmbeddingError(f"Query embedding failed ({type(exc).__name__}).")
            error.__cause__ = exc
        self.query_fallbacks += 1
        self._pause_queries(error)
        raise error

    # -- public API ----------------------------------------------
    def embed_query(self, text: str) -> list[float]:
        if not text or not text.strip():
            raise ValueError("Cannot embed empty query")
        key = " ".join(text.split())
        size = getattr(self.settings, "query_embedding_cache_size", 0)
        if size:
            with self._query_cache_lock:
                cached = self._query_cache.get(key)
                if cached is not None:
                    self._query_cache.move_to_end(key)
                    self.query_cache_hits += 1
                    return list(cached)
        vector = self._embed_query_remote(format_query(text.strip()))
        if size:
            with self._query_cache_lock:
                self._query_cache[key] = vector
                self._query_cache.move_to_end(key)
                while len(self._query_cache) > size:
                    self._query_cache.popitem(last=False)
        return list(vector)

    def embed_documents(self, texts: list[str], titles: list[Optional[str]] | None = None) -> list[list[float]]:
        if not texts:
            return []
        if any(not t or not t.strip() for t in texts):
            raise ValueError("Cannot embed empty document text")
        titles = titles or [None] * len(texts)
        out: list[list[float]] = []
        bs = self.settings.embed_batch_size
        for i in range(0, len(texts), bs):
            batch = [format_document(t.strip(), ttl) for t, ttl in zip(texts[i:i + bs], titles[i:i + bs])]
            out.extend(self._embed_formatted(batch))
        return out
