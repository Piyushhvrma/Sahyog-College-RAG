"""Interactive query-embedding policy: a Gemini problem costs a search the vector leg, never a long wait.

Covers Retry-After handling, short backoff, per-attempt timeouts cut to the request budget, the hard wall-clock
budget, daily quota exhaustion, server errors, malformed embeddings, the pause after a failure, keyword fallback
through /search, and that ingestion keeps its own (unchanged) retry policy. All but one test run on a fake clock
patched into the embedder module only; the wall-clock test blocks a fake client on an Event."""
import logging
import math
import threading
import time as real_time
from types import SimpleNamespace

import httpx
import mongomock
import pytest
from fastapi.testclient import TestClient
# Imported up front: _call imports the SDK on first use (about 1.3 s cold), which would otherwise eat a 0.5 s
# test budget and make the real-time tests depend on test order.
from google.genai import errors as _genai_errors, types as _genai_types  # noqa: F401
from pydantic import ValidationError

import app.embeddings.gemini_embedder as ge
import app.retrieval.hybrid_search as hs
from app.api import routes
from app.config.settings import Settings
from app.embeddings.gemini_embedder import (
    EmbeddingError,
    EmbeddingQuotaError,
    EmbeddingRateLimitError,
    EmbeddingTimeoutError,
    EmbeddingUnavailableError,
    GeminiEmbedder,
)
from app.main import create_app
from app.vectorstore.mongo_client import CHUNKS
from tests.conftest import SECRET

FAKE_KEY = "fake-gemini-key-for-tests"


class Clock:
    """Fake monotonic clock; sleeping advances it instantly."""

    def __init__(self):
        self.now, self.sleeps = 1000.0, []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(ge, "time", c)          # only the embedder's view of time; threading is untouched
    return c


def api_error(code, retry_after=None, quota=False, message="upstream detail"):
    from google.genai import errors
    body = {"error": {"message": message, "status": "RESOURCE_EXHAUSTED" if code == 429 else "UNAVAILABLE"}}
    if quota:
        body["error"]["details"] = [{"quotaId": "EmbedContentRequestsPerDayPerProjectPerModel-FreeTier"}]
    response = SimpleNamespace(headers={"Retry-After": str(retry_after)}) if retry_after is not None else None
    return errors.APIError(code, body, response=response)


def ok(dims=768, value=0.1, n=1):
    return SimpleNamespace(embeddings=[SimpleNamespace(values=[value] * dims) for _ in range(n)])


class Script:
    """embed_content plays scripted steps: an exception, ("slow", seconds, step), a response, or "ok"."""

    def __init__(self, clock=None, *steps):
        self.clock, self.steps, self.calls = clock, list(steps), []

    def embed_content(self, model, contents, config):
        self.calls.append(config)
        step = self.steps.pop(0) if self.steps else "ok"
        if isinstance(step, tuple) and step[0] == "slow":
            self.clock.now += step[1]
            step = step[2]
        if isinstance(step, BaseException):
            raise step
        return ok() if step == "ok" else step

    def timeouts(self):
        return [c.http_options.timeout if c.http_options else None for c in self.calls]


def make(script, **kw):
    settings = Settings(_env_file=None, gemini_api_key=FAKE_KEY, **kw)
    return GeminiEmbedder(settings=settings, client=SimpleNamespace(models=script))


# --- settings -----------------------------------------------------------------------------------------------
def test_query_policy_defaults_and_bounds():
    s = Settings(_env_file=None)
    assert (s.query_embed_timeout_s, s.query_embed_budget_s, s.query_embed_max_attempts,
            s.query_embed_max_retry_wait_s, s.query_embed_cooldown_s) == (4.0, 6.0, 2, 1.0, 30.0)
    for bad in ({"query_embed_budget_s": 31}, {"query_embed_max_retry_wait_s": 6}, {"query_embed_max_attempts": 4},
                {"query_embed_timeout_s": 0.1}):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, **bad)


# --- rate limits and Retry-After ----------------------------------------------------------------------------
def test_long_retry_after_is_not_waited_for(clock):
    script = Script(clock, api_error(429, retry_after=7))
    with pytest.raises(EmbeddingRateLimitError):
        make(script).embed_query("what is paging")
    assert len(script.calls) == 1 and clock.sleeps == []          # fails over at once instead of sleeping 7 s


def test_short_retry_after_is_respected(clock):
    script = Script(clock, api_error(429, retry_after=1), "ok")
    assert len(make(script).embed_query("what is paging")) == 768
    assert clock.sleeps == [1.0] and len(script.calls) == 2


def test_retry_without_retry_after_uses_the_short_query_backoff(clock):
    script = Script(clock, api_error(503), "ok")
    assert len(make(script).embed_query("what is paging")) == 768
    assert clock.sleeps == [ge.QUERY_RETRY_BACKOFF_S]               # not ingestion's 1-2 s


def test_persistent_server_errors_stop_after_the_attempt_limit(clock):
    script = Script(clock, api_error(503), api_error(503), api_error(503))
    with pytest.raises(EmbeddingError) as raised:
        make(script).embed_query("what is paging")
    assert not isinstance(raised.value, EmbeddingRateLimitError)
    assert len(script.calls) == 2 and clock.sleeps == [ge.QUERY_RETRY_BACKOFF_S]


def test_non_retryable_api_error_is_not_retried(clock):
    script = Script(clock, api_error(400))
    with pytest.raises(EmbeddingError):
        make(script).embed_query("what is paging")
    assert len(script.calls) == 1


# --- time budget ----------------------------------------------------------------------------------------------
def test_each_attempt_timeout_is_cut_to_the_remaining_budget(clock):
    script = Script(clock, ("slow", 4.0, httpx.ReadTimeout("read timed out")),
                    ("slow", 1.5, httpx.ReadTimeout("read timed out")))
    start = clock.now
    with pytest.raises(EmbeddingTimeoutError):
        make(script).embed_query("what is paging")
    # 4.0 s attempt, 0.5 s backoff, then only the 1.5 s left of the 6 s budget
    assert script.timeouts() == [4000, 1500]
    assert clock.now - start <= Settings(_env_file=None).query_embed_budget_s


def test_no_retry_when_too_little_budget_is_left(clock):
    script = Script(clock, ("slow", 5.6, httpx.ConnectTimeout("connect timed out")))
    with pytest.raises(EmbeddingTimeoutError):
        make(script).embed_query("what is paging")
    assert len(script.calls) == 1 and clock.sleeps == []


def test_transport_failure_is_retried_once_then_reported(clock):
    script = Script(clock, httpx.ConnectError("reset"), httpx.ConnectError("reset"))
    with pytest.raises(EmbeddingError) as raised:
        make(script).embed_query("what is paging")
    assert not isinstance(raised.value, EmbeddingTimeoutError) and len(script.calls) == 2


def test_wall_clock_budget_holds_even_when_the_client_hangs():
    release = threading.Event()

    class Hanging:
        calls = 0

        def embed_content(self, model, contents, config):
            Hanging.calls += 1
            release.wait(10)                    # ignores its HTTP timeout, like a trickling response
            return ok()

    embedder = make(Hanging(), query_embed_budget_s=0.5, query_embed_timeout_s=0.5)
    try:
        started = real_time.monotonic()
        with pytest.raises(EmbeddingTimeoutError):
            embedder.embed_query("what is paging")
        assert real_time.monotonic() - started < 2.0
        started = real_time.monotonic()
        with pytest.raises(EmbeddingUnavailableError):   # paused: the next search does not wait again
            embedder.embed_query("another question")
        assert real_time.monotonic() - started < 0.2 and Hanging.calls == 1
    finally:
        release.set()
        embedder.close()


# --- quota, pause and cache -----------------------------------------------------------------------------------
def test_daily_quota_fails_fast_and_pauses_query_embeddings(clock):
    script = Script(clock, api_error(429, quota=True))
    embedder = make(script)
    with pytest.raises(EmbeddingQuotaError):
        embedder.embed_query("what is paging")
    with pytest.raises(EmbeddingUnavailableError):
        embedder.embed_query("what is segmentation")
    assert len(script.calls) == 1 and clock.sleeps == []          # no Gemini call while paused
    clock.now += 30.1
    assert len(embedder.embed_query("what is segmentation")) == 768
    assert len(script.calls) == 2 and embedder.query_fallbacks == 2


def test_pause_follows_a_longer_retry_after(clock):
    script = Script(clock, api_error(429, retry_after=20))
    embedder = make(script, query_embed_cooldown_s=5)
    with pytest.raises(EmbeddingRateLimitError):
        embedder.embed_query("what is paging")
    clock.now += 10
    with pytest.raises(EmbeddingUnavailableError):
        embedder.embed_query("what is paging")
    clock.now += 10.1
    assert len(embedder.embed_query("what is paging")) == 768


def test_cooldown_zero_disables_the_pause(clock):
    script = Script(clock, api_error(503), api_error(503), "ok")
    embedder = make(script, query_embed_cooldown_s=0)
    with pytest.raises(EmbeddingError):
        embedder.embed_query("what is paging")
    assert len(embedder.embed_query("what is paging")) == 768


def test_cached_queries_are_still_served_while_paused(clock):
    script = Script(clock, "ok", api_error(429, quota=True))
    embedder = make(script)
    first = embedder.embed_query("what is paging")
    with pytest.raises(EmbeddingQuotaError):
        embedder.embed_query("what is thrashing")
    assert embedder.embed_query("what is paging") == first and len(script.calls) == 2


# --- malformed responses -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("response", [
    SimpleNamespace(embeddings=None),
    SimpleNamespace(embeddings=[]),
    SimpleNamespace(embeddings=[SimpleNamespace(values=None)]),
    ok(dims=3072),
    ok(n=2),
    ok(value=math.nan),
    ok(value="x"),
    ValueError("unparseable response body"),
], ids=["no-embeddings", "empty", "no-values", "wrong-dims", "two-vectors", "nan", "non-numeric", "sdk-error"])
def test_malformed_embeddings_are_rejected_as_embedding_errors(clock, response):
    script = Script(clock, response)
    embedder = make(script)
    with pytest.raises(EmbeddingError):
        embedder.embed_query("what is paging")
    assert len(script.calls) == 1                                 # one request per query, no batch fallback
    with pytest.raises(EmbeddingUnavailableError):
        embedder.embed_query("what is paging")


# --- ingestion keeps its own policy -----------------------------------------------------------------------------
def test_ingestion_policy_is_unchanged(clock):
    script = Script(clock, api_error(503), "ok")
    embedder = make(script)
    assert len(embedder.embed_documents(["Q1. Explain paging."])) == 1
    assert clock.sleeps.count(1) == 1                               # ingestion backoff min(2**0, 2) s
    assert script.timeouts() == [None, None]                        # the client's 10 s timeout, no budget cut


def test_ingestion_failures_do_not_pause_searches(clock):
    script = Script(clock, api_error(429, quota=True), "ok")
    embedder = make(script)
    with pytest.raises(EmbeddingQuotaError):
        embedder.embed_documents(["Q1. Explain paging."])
    assert len(embedder.embed_query("what is paging")) == 768


# --- keyword fallback through /search ----------------------------------------------------------------------------
def _keyword_leg(db):
    """Keyword stand-in that really queries the (mongomock) database with the filters it is given."""
    def search(_db, query, limit, filters, index_name):
        words = [w for w in query.lower().split() if len(w) > 3]
        rows = [r for r in db[CHUNKS].find(dict(filters), {"embedding": 0})
                if any(w in r["text"].lower() for w in words)]
        return rows[:limit], "atlas_search"
    return search


def test_search_falls_back_to_approved_keyword_results_without_leaking_details(clock, monkeypatch, caplog):
    db = mongomock.MongoClient()["fallback"]
    db[CHUNKS].insert_many([
        {"_id": "ok1", "document_id": "d1", "file_name": "OS.pdf", "page_number": 2, "chunk_index": 0,
         "approved": True, "text": "Q2. Explain demand paging with a diagram."},
        {"_id": "no1", "document_id": "d2", "file_name": "Pending.pdf", "page_number": 1, "chunk_index": 0,
         "approved": False, "text": "Q5. Explain demand paging and thrashing."},
    ])
    monkeypatch.setattr(hs, "keyword_search", _keyword_leg(db))
    monkeypatch.setattr(hs, "vector_search", lambda *_a, **_k: pytest.fail("no vector search without a vector"))
    script = Script(clock, api_error(429, retry_after=20, message="quota project 12345 detail"))
    embedder = make(script)
    app = create_app()
    app.dependency_overrides[routes.get_database] = lambda: db
    app.dependency_overrides[routes.get_settings] = lambda: Settings(
        _env_file=None, rag_service_secret=SECRET, vector_search_enabled=True, passage_paper_labels=False)
    app.dependency_overrides[routes.get_embedder] = lambda: embedder
    client = TestClient(app)
    query = "explain demand paging"

    with caplog.at_level(logging.INFO):
        first = client.post("/search", headers={"X-RAG-Secret": SECRET}, json={"query": query})
        second = client.post("/search", headers={"X-RAG-Secret": SECRET}, json={"query": query + " again"})

    for response, error in ((first, "EmbeddingRateLimitError"), (second, "EmbeddingUnavailableError")):
        assert response.status_code == 200
        body = response.json()
        assert [r["chunk_id"] for r in body["results"]] == ["ok1"]      # approved only, still answered
        assert body["count"] == 1 and body["results"][0]["metadata"]["approved"] is True
        assert body["retrieval"]["fusion"] == f"keyword_only (vector unavailable: {error})"
    assert len(script.calls) == 1 and clock.sleeps == []                # one fast failure, then paused
    messages = [r.getMessage() for r in caplog.records]
    assert any("paused" in m for m in messages)
    for m in messages:
        assert "paging" not in m and FAKE_KEY not in m and "12345" not in m
    paused = [r for r in caplog.records if "EmbeddingUnavailableError" in r.getMessage()]
    assert paused and all(r.levelno == logging.INFO for r in paused)    # no warning flood while paused
    embedder.close()


# --- concurrency ---------------------------------------------------------------------------------------------------
def _run_threads(target, n):
    start, errors_seen, threads = threading.Event(), [], []

    def body(i):
        start.wait()
        try:
            target(i)
        except Exception as exc:  # noqa: BLE001 - collected for assertions
            errors_seen.append(exc)

    for i in range(n):
        threads.append(threading.Thread(target=body, args=(i,)))
        threads[-1].start()
    start.set()
    for t in threads:
        t.join(10)
    assert not any(t.is_alive() for t in threads)
    return errors_seen


def test_simultaneous_failures_leave_one_consistent_pause(clock):
    returned, lock = [], threading.Lock()

    class RateLimited:
        def embed_content(self, model, contents, config):
            with lock:
                retry_after = 6 + len(returned)         # 6, 7, 8 ... seconds, all above the 1 s wait cap
                returned.append(retry_after)
            raise api_error(429, retry_after=retry_after)

    embedder = make(RateLimited(), query_embed_cooldown_s=5)
    started = clock.now
    errors_seen = _run_threads(lambda i: embedder.embed_query(f"question {i}"), 16)
    assert len(errors_seen) == 16 and all(isinstance(e, EmbeddingError) for e in errors_seen)
    assert 1 <= len(returned) <= 16 and clock.sleeps == []
    # the pause ends at the latest Retry-After any thread saw, never earlier, whatever the interleaving
    assert embedder._query_paused_until == started + max(returned)
    calls = len(returned)
    with pytest.raises(EmbeddingUnavailableError):
        embedder.embed_query("one more")
    assert len(returned) == calls
    embedder.close()


def test_saturated_pool_bounds_every_caller_and_cancels_queued_work():
    release, lock, state = threading.Event(), threading.Lock(), {"calls": 0, "running": 0, "peak": 0}

    class Hanging:
        def embed_content(self, model, contents, config):
            with lock:
                state["calls"] += 1
                state["running"] += 1
                state["peak"] = max(state["peak"], state["running"])
            release.wait(10)
            with lock:
                state["running"] -= 1
            return ok()

    embedder = make(Hanging(), query_embed_budget_s=0.5, query_embed_timeout_s=0.5, query_embed_cooldown_s=0)
    waits = []

    def search(i):
        started = real_time.monotonic()
        try:
            embedder.embed_query(f"question {i}")
        finally:
            waits.append(real_time.monotonic() - started)

    try:
        errors_seen = _run_threads(search, 2 * ge.QUERY_WORKERS)
        assert len(errors_seen) == 2 * ge.QUERY_WORKERS
        assert all(isinstance(e, EmbeddingTimeoutError) for e in errors_seen)
        assert max(waits) < 2.0                                  # nobody waits for a stuck worker
        assert state["peak"] <= ge.QUERY_WORKERS
    finally:
        release.set()
        pool = embedder._query_pool
        pool.shutdown(wait=True)
    assert state["calls"] == ge.QUERY_WORKERS                    # queued requests were cancelled, never sent
    embedder.close()


def test_concurrent_first_searches_build_a_single_client(monkeypatch):
    from google import genai
    built = []

    def fake_client(**kwargs):
        real_time.sleep(0.05)                                     # widen the race window
        built.append(kwargs["http_options"].timeout)
        return SimpleNamespace(models=Script(None))

    monkeypatch.setattr(genai, "Client", fake_client)
    embedder = GeminiEmbedder(settings=Settings(_env_file=None, gemini_api_key=FAKE_KEY))
    vectors = []
    errors_seen = _run_threads(lambda i: vectors.append(embedder.embed_query(f"question {i}")), 8)
    assert errors_seen == [] and len(vectors) == 8
    assert built == [ge.EMBEDDING_HTTP_TIMEOUT_MS]
    embedder.close()


def test_retry_after_above_30_seconds_is_capped_for_the_pause(clock):
    script = Script(clock, api_error(429, retry_after=120))
    embedder = make(script, query_embed_cooldown_s=5)
    with pytest.raises(EmbeddingRateLimitError):
        embedder.embed_query("what is paging")
    clock.now += 29.9
    with pytest.raises(EmbeddingUnavailableError):
        embedder.embed_query("what is paging")
    clock.now += 0.2
    assert len(embedder.embed_query("what is paging")) == 768      # MAX_RETRY_AFTER_SECONDS (30 s) caps the pause


def test_retry_wait_cap_below_the_backoff_disables_retries(clock):
    script = Script(clock, api_error(503), "ok")
    with pytest.raises(EmbeddingError):
        make(script, query_embed_max_retry_wait_s=0).embed_query("what is paging")
    assert len(script.calls) == 1 and clock.sleeps == []
