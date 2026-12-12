"""Central configuration (pydantic-settings v2). All paths resolve relative to the project root."""
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    environment: Literal["development", "production", "test"] = "development"
    log_level: str = "INFO"
    rag_service_secret: str = ""

    mongo_uri: str = ""
    mongo_db_name: str = "sahyog_rag"

    gemini_api_key: str = ""
    embedding_model: str = "gemini-embedding-2"
    embedding_dimensions: int = 768

    google_credentials_path: str = "./secrets/credentials.json"
    google_token_path: str = "./secrets/token.json"
    drive_root_folder_id: str = ""
    drive_interactive_auth: bool = True
    max_download_mb: int = 50
    local_knowledge_dir: str = "./knowledge"

    tesseract_cmd: str = ""
    ocr_enabled: bool = True
    # Resource limits for untrusted files (the largest indexed PDF has 60 pages, all OCR).
    max_pdf_pages: int = Field(default=500, ge=1, le=10000)      # larger PDFs fail with an extraction error
    max_ocr_pages: int = Field(default=200, ge=0, le=10000)      # OCR stops after this many pages per file
    ocr_max_pixels: int = Field(default=25_000_000, ge=1_000_000, le=200_000_000)  # per rendered page/image

    chunk_target_tokens: int = Field(default=800, ge=100, le=4000)
    chunk_overlap_tokens: int = Field(default=100, ge=0)
    # Cap for one chunk: a whole question with its sub-parts may exceed the target up to this size. The effective
    # cap is max(CHUNK_MAX_TOKENS, CHUNK_TARGET_TOKENS), so it only matters when the target is lower. With
    # target 400 / overlap 50, chunks stay below ~1,700 characters (the portal sends at most 1,800 per passage).
    chunk_max_tokens: int = Field(default=425, ge=100, le=4000)

    search_top_k: int = Field(default=5, ge=1, le=10)
    # Query-time passage shaping (no re-ingestion needed). A stored chunk longer than passage_max_chars is
    # returned as its most query-relevant verbatim excerpt, so the portal's 1,800-character cut never hides
    # the matching question. Paper labels add the subject/exam/session printed in the paper's own header.
    passage_max_chars: int = Field(default=1650, ge=400, le=8000)
    passage_paper_labels: bool = True
    # Results whose text overlaps an earlier result this much (word-trigram Jaccard) are copies of the same
    # page in another compilation and are skipped.
    near_duplicate_threshold: float = Field(default=0.6, ge=0.3, le=1.0)
    rrf_keyword_weight: float = Field(default=1.0, ge=0.0, le=5.0)
    rrf_vector_weight: float = Field(default=1.0, ge=0.0, le=5.0)
    # Abstention floors (Atlas vectorSearchScore for cosine, (1 + cos) / 2), applied only when the vector leg ran.
    # Vector-only results below VECTOR_MIN_SCORE and relaxed-keyword results below RELAXED_MIN_SCORE are dropped, so a
    # topic the corpus lacks gets no sources instead of its nearest neighbours. Calibrated for gemini-embedding-2 at
    # 768 dimensions: out-of-corpus questions scored at most 0.819 (vector) and 0.807 (relaxed keyword hits).
    vector_min_score: float = Field(default=0.82, ge=0.0, le=1.0)
    relaxed_min_score: float = Field(default=0.81, ge=0.0, le=1.0)
    # A purely semantic answer (no keyword evidence) also needs its best chunk to stand out: top-1 minus the rank-20
    # vector score >= SEMANTIC_MIN_MARGIN. Answerable paraphrases measured >= 0.022; flat out-of-corpus profiles <= 0.012.
    semantic_min_margin: float = Field(default=0.015, ge=0.0, le=0.2)
    query_embedding_cache_size: int = Field(default=256, ge=0, le=5000)
    # Interactive query embeddings (the hybrid search's vector leg). A failure only costs the vector leg: the search
    # answers from keyword retrieval instead. So a search never waits long for Gemini: each attempt has its own HTTP
    # timeout, a retry whose delay (the Retry-After, else a 0.5 s backoff) exceeds QUERY_EMBED_MAX_RETRY_WAIT_S is not
    # made (below 0.5 no retries at all), and the whole embedding (attempts, waits, SDK start-up on the first search)
    # is cut off at QUERY_EMBED_BUDGET_S. After a failure, searches in this process skip Gemini for
    # QUERY_EMBED_COOLDOWN_S, or the server's Retry-After if longer (Retry-After is capped at 30 s), so they fall back
    # at once instead of each paying for another failing call. Ingestion keeps its own policy (EMBED_* settings).
    query_embed_timeout_s: float = Field(default=4.0, ge=0.5, le=30.0)
    query_embed_budget_s: float = Field(default=6.0, ge=0.5, le=30.0)
    query_embed_max_attempts: int = Field(default=2, ge=1, le=3)
    query_embed_max_retry_wait_s: float = Field(default=1.0, ge=0.0, le=5.0)
    query_embed_cooldown_s: float = Field(default=30.0, ge=0.0, le=600.0)
    rag_text_search_index_name: str = "rag_text_index"
    vector_search_enabled: bool = True
    link_visible: bool = False
    auto_approve: bool = False
    auto_sync_enabled: bool = False
    sync_interval_minutes: int = Field(default=360, ge=1, le=10080)
    embed_batch_size: int = Field(default=16, ge=1, le=100)
    embed_min_interval_s: float = Field(default=0.7, ge=0)
    # PYQ analytics: build the in-memory index in the background at startup, and let a request wait at most
    # this long for an in-progress build before answering 503 "warming_up" (kept well below the portal's
    # 60 s RAG timeout). Defaults need no environment change.
    analytics_prebuild: bool = True
    analytics_wait_seconds: int = Field(default=20, ge=1, le=50)

    @field_validator("embedding_dimensions")
    @classmethod
    def _dims(cls, v: int) -> int:
        if v < 64 or v > 3072:
            raise ValueError("EMBEDDING_DIMENSIONS must be between 64 and 3072")
        return v

    @field_validator("chunk_overlap_tokens")
    @classmethod
    def _overlap(cls, v: int, info) -> int:
        target = info.data.get("chunk_target_tokens", 800)
        if v >= target:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_TARGET_TOKENS")
        return v

    # ---- helpers -------------------------------------------------
    @staticmethod
    def _resolve(p: str) -> Path:
        path = Path(p).expanduser()
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    @property
    def credentials_file(self) -> Path:
        return self._resolve(self.google_credentials_path)

    @property
    def token_file(self) -> Path:
        return self._resolve(self.google_token_path)

    @property
    def local_knowledge_path(self) -> Path:
        return self._resolve(self.local_knowledge_dir)

    @property
    def data_dir(self) -> Path:
        return PROJECT_ROOT / "data"

    @property
    def extracted_dir(self) -> Path:
        return self.data_dir / "extracted"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"

    def missing_for(self, *groups: str) -> list[str]:
        """Return names of required-but-empty variables for the given feature groups."""
        needs = {
            "api": ["rag_service_secret", "mongo_uri"],
            "mongo": ["mongo_uri"],
            "gemini": ["gemini_api_key"],
            "drive": ["drive_root_folder_id"],
            "local": ["local_knowledge_dir"],
        }
        missing: list[str] = []
        for g in groups:
            for name in needs[g]:
                if not getattr(self, name):
                    missing.append(name.upper())
        return sorted(set(missing))


@lru_cache
def get_settings() -> Settings:
    return Settings()
