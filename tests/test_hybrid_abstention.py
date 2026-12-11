"""Hybrid retrieval with the vector leg on: relevance floors (out-of-corpus abstention), vector-leg fallback,
approved-only and metadata filters on both legs, and the /search contract when nothing reliable is found."""
import math

import httpx
import mongomock
import pytest
from fastapi.testclient import TestClient
from pymongo.errors import OperationFailure

import app.retrieval.hybrid_search as hs
from app.api import routes
from app.config.settings import Settings
from app.embeddings.gemini_embedder import EmbeddingQuotaError, EmbeddingRateLimitError
from app.main import create_app
from app.vectorstore.mongo_client import CHUNKS
from tests.conftest import SECRET

PAGE = "Q1. Explain the working of a two pass assembler with a neat diagram."


def _row(rid, doc="d", text=PAGE, **extra):
    return {"_id": rid, "document_id": doc, "file_name": f"{doc}.pdf", "text": text, "page_number": 1,
            "chunk_index": 0, "approved": True, **extra}


def _settings(**kw):
    return Settings(_env_file=None, vector_search_enabled=True, passage_paper_labels=False, **kw)


class FixedEmbedder:
    def __init__(self, vector=(1.0, 0.0, 0.0)):
        self.vector, self.calls = list(vector), 0

    def embed_query(self, _q):
        self.calls += 1
        return self.vector


class FailingEmbedder:
    def __init__(self, exc):
        self.exc = exc

    def embed_query(self, _q):
        raise self.exc


def _legs(monkeypatch, kw_rows, kw_engine, vec_rows, seen=None):
    def kw(_db, _query, limit, filters, index_name):
        if seen is not None:
            seen["kw"] = dict(filters)
        return [dict(r) for r in kw_rows], kw_engine

    def vec(_db, _qv, limit=20, filters=None):
        if seen is not None:
            seen["vec"] = dict(filters or {})
        return [dict(r) for r in vec_rows]

    monkeypatch.setattr(hs, "keyword_search", kw)
    monkeypatch.setattr(hs, "vector_search", vec)


# --- relevance_floor --------------------------------------------------------------------------------------
def test_defaults_are_the_calibrated_floors():
    s = Settings(_env_file=None)
    assert (s.vector_min_score, s.relaxed_min_score) == (0.82, 0.81)


def test_strict_keyword_matches_are_kept_whatever_their_vector_score():
    kw = [_row("a"), _row("b")]
    vec = [_row("a", _vscore=0.70), _row("v", _vscore=0.79)]
    kept_kw, kept_vec, dropped = hs.relevance_floor(None, [1.0], kw, "atlas_search", vec, _settings())
    assert [r["_id"] for r in kept_kw] == ["a", "b"]
    assert [r["_id"] for r in kept_vec] == ["a"]          # "a" matched every term; "v" is a weak vector-only hit
    assert dropped == 1


def test_vector_only_results_need_the_vector_floor():
    vec = [_row("x", _vscore=0.86), _row("y", _vscore=0.8199), _row("z", _vscore=0.82)]
    _, kept, dropped = hs.relevance_floor(None, [1.0], [], "text_index", vec, _settings())
    assert [r["_id"] for r in kept] == ["x", "z"] and dropped == 1


def test_relaxed_keyword_hits_need_their_own_vector_score(monkeypatch):
    kw = [_row("in_vec"), _row("stored_low"), _row("stored_high"), _row("no_vector")]
    vec = [_row("in_vec", _vscore=0.84)]
    monkeypatch.setattr(hs, "stored_vector_scores",
                        lambda _db, _qv, rows: {"stored_low": 0.79, "stored_high": 0.83})
    kept_kw, kept_vec, dropped = hs.relevance_floor(None, [1.0], kw, "atlas_search_relaxed", vec, _settings())
    assert [r["_id"] for r in kept_kw] == ["in_vec", "stored_high", "no_vector"]   # missing vector: never hidden
    assert [r["_id"] for r in kept_vec] == ["in_vec"] and dropped == 1


def test_floors_can_be_disabled():
    vec = [_row("y", _vscore=0.60)]
    _, kept, dropped = hs.relevance_floor(None, [1.0], [], "text_index", vec,
                                          _settings(vector_min_score=0.0, relaxed_min_score=0.0))
    assert [r["_id"] for r in kept] == ["y"] and dropped == 0


def test_stored_vector_scores_reads_only_approved_chunks_and_matches_atlas_formula():
    db = mongomock.MongoClient()["scores"]
    db[CHUNKS].insert_many([
        {"_id": "same", "approved": True, "embedding": [2.0, 0.0, 0.0]},
        {"_id": "orth", "approved": True, "embedding": [0.0, 1.0, 0.0]},
        {"_id": "pending", "approved": False, "embedding": [1.0, 0.0, 0.0]},
        {"_id": "bad_dims", "approved": True, "embedding": [1.0, 0.0]},
    ])
    out = hs.stored_vector_scores(db, [1.0, 0.0, 0.0], [{"_id": i} for i in ("same", "orth", "pending", "bad_dims")])
    assert math.isclose(out["same"], 1.0) and math.isclose(out["orth"], 0.5)
    assert "pending" not in out and "bad_dims" not in out


# --- hybrid_search end to end ------------------------------------------------------------------------------
def test_out_of_corpus_question_gets_no_sources(monkeypatch):
    _legs(monkeypatch, [], "text_index", [_row("n1", _vscore=0.80), _row("n2", "e", _vscore=0.79)])
    out = hs.hybrid_search(mongomock.MongoClient()["t"], FixedEmbedder(), "Explain the Krebs cycle",
                           settings=_settings())
    assert out["results"] == []
    assert out["retrieval"]["match"] == "none" and out["retrieval"]["weak_matches_dropped"] == 2


def test_out_of_corpus_relaxed_keyword_noise_is_dropped(monkeypatch):
    noise = [_row("k1", text="Side effects of the transformer losses"), _row("k2", "e", text="effects of noise")]
    _legs(monkeypatch, noise, "atlas_search_relaxed", [_row("v1", _vscore=0.80)])
    monkeypatch.setattr(hs, "stored_vector_scores", lambda _db, _qv, rows: {r["_id"]: 0.76 for r in rows})
    out = hs.hybrid_search(mongomock.MongoClient()["t"], FixedEmbedder(), "side effects of paracetamol",
                           settings=_settings())
    assert out["results"] == [] and out["retrieval"]["match"] == "none"


def test_paraphrase_with_strong_semantic_match_is_answered(monkeypatch):
    _legs(monkeypatch, [], "text_index", [_row("good", _vscore=0.86), _row("weak", "e", _vscore=0.80)])
    out = hs.hybrid_search(mongomock.MongoClient()["t"], FixedEmbedder(), "assembler that reads source twice",
                           settings=_settings())
    assert [r["chunk_id"] for r in out["results"]] == ["good"]
    assert out["retrieval"]["match"] == "semantic_only" and out["retrieval"]["fusion"].startswith("rrf")


def test_exact_question_keeps_keyword_hits_and_adds_strong_vector_hits(monkeypatch):
    _legs(monkeypatch, [_row("exact")], "atlas_search",
          [_row("exact", _vscore=0.78),
           _row("related", "e", text="Q4. Describe the data structures of pass one of an assembler.", _vscore=0.85),
           _row("noise", "f", text="Q2. State Kirchhoff's laws with examples.", _vscore=0.80)])
    out = hs.hybrid_search(mongomock.MongoClient()["t"], FixedEmbedder(), "two pass assembler",
                           top_k=5, settings=_settings())
    ids = [r["chunk_id"] for r in out["results"]]
    assert "exact" in ids and "related" in ids and "noise" not in ids
    assert out["retrieval"]["match"] == "all_terms"


def test_multi_document_results_keep_their_own_citations(monkeypatch):
    rows = [_row(f"c{i}", f"doc{i}", text=f"Q{i}. Explain Newton's rings experiment part {i}.", page_number=i + 1)
            for i in range(4)]
    _legs(monkeypatch, rows, "atlas_search", [])
    out = hs.hybrid_search(mongomock.MongoClient()["t"], FixedEmbedder(), "newton's rings", top_k=4,
                           settings=_settings())
    assert {(r["chunk_id"], r["document_id"], r["page_number"]) for r in out["results"]} == {
        (f"c{i}", f"doc{i}", i + 1) for i in range(4)}
    assert all(r["text"].strip() for r in out["results"])


@pytest.mark.parametrize("exc", [
    EmbeddingQuotaError("daily quota", retry_after=5),
    EmbeddingRateLimitError("per-minute limit", retry_after=3),
    httpx.ConnectError("connection reset"),
    OperationFailure("vector index missing"),
])
def test_vector_leg_failure_falls_back_to_unfiltered_keyword_results(monkeypatch, exc):
    kw = [_row("k1"), _row("k2", "e", text="Q3. Differentiate between a macro and a subroutine.")]
    _legs(monkeypatch, kw, "atlas_search_relaxed", [])
    monkeypatch.setattr(hs, "stored_vector_scores", lambda *_a: pytest.fail("no vector, no floor"))
    out = hs.hybrid_search(mongomock.MongoClient()["t"], FailingEmbedder(exc), "assembler passes",
                           settings=_settings())
    assert [r["chunk_id"] for r in out["results"]] == ["k1", "k2"]    # today's keyword behaviour, unchanged
    assert out["retrieval"]["fusion"].startswith("keyword_only (vector unavailable")
    assert out["retrieval"]["weak_matches_dropped"] == 0


def test_keyword_only_mode_never_embeds_or_filters(monkeypatch):
    class NoEmbed:
        def embed_query(self, _q):
            raise AssertionError("keyword-only search must not call Gemini")

    _legs(monkeypatch, [_row("k1")], "atlas_search_relaxed", [])
    out = hs.hybrid_search(mongomock.MongoClient()["t"], NoEmbed(), "assembler",
                           settings=Settings(_env_file=None, vector_search_enabled=False))
    assert [r["chunk_id"] for r in out["results"]] == ["k1"] and out["retrieval"]["fusion"] == "keyword_only"


def test_both_legs_receive_approved_and_metadata_filters(monkeypatch):
    seen = {}
    _legs(monkeypatch, [_row("k1")], "atlas_search", [_row("k1", _vscore=0.9)], seen)
    flt = {"approved": False, "subject": "Wireless Communication", "semester": 6, "academic_year": "2022",
           "doc_type": "pyq", "branch": "ECE"}
    hs.hybrid_search(mongomock.MongoClient()["t"], FixedEmbedder(), "fading", filters=flt, settings=_settings())
    for leg in ("kw", "vec"):
        assert seen[leg]["approved"] is True                       # a caller can never lift the approval filter
        assert {k: seen[leg][k] for k in ("subject", "semester", "academic_year", "doc_type", "branch")} == {
            k: flt[k] for k in ("subject", "semester", "academic_year", "doc_type", "branch")}


def test_vector_search_pipeline_always_filters_on_approved():
    from app.vectorstore import vector_search as vs

    class Capture:
        def __init__(self):
            self.pipeline = None

        def aggregate(self, pipeline):
            self.pipeline = pipeline
            return []

    coll = Capture()
    vs.vector_search({CHUNKS: coll}, [0.1] * 768, limit=10, filters={"approved": False, "subject": "X"})
    stage = coll.pipeline[0]["$vectorSearch"]
    assert stage["filter"] == {"approved": True, "subject": "X"} and stage["index"] == "rag_vector_index"
    assert {"$project": {"embedding": 0}} in coll.pipeline                # vectors never leave the service


# --- /search contract ---------------------------------------------------------------------------------------
def test_search_endpoint_returns_an_empty_valid_response_when_nothing_is_reliable(monkeypatch):
    db = mongomock.MongoClient()["abstain"]
    db[CHUNKS].insert_one({"_id": "c1", "approved": True, "text": "Paging divides memory into frames."})
    app = create_app()
    app.dependency_overrides[routes.get_database] = lambda: db
    app.dependency_overrides[routes.get_settings] = lambda: _settings(rag_service_secret=SECRET)
    app.dependency_overrides[routes.get_embedder] = lambda: FixedEmbedder()
    _legs(monkeypatch, [], "text_index", [_row("n1", _vscore=0.79)])
    response = TestClient(app).post("/search", headers={"X-RAG-Secret": SECRET},
                                    json={"query": "Describe the plot of Hamlet"})
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 0 and body["results"] == []                 # the portal's "not found" path
    assert body["retrieval"]["match"] == "none"
    assert set(body) == {"query", "rewritten_query", "count", "results", "retrieval"}


def test_search_endpoint_still_requires_the_secret_with_vector_search_on():
    app = create_app()
    app.dependency_overrides[routes.get_settings] = lambda: _settings(rag_service_secret=SECRET)
    client = TestClient(app)
    assert client.post("/search", json={"query": "paging"}).status_code == 401
    assert client.post("/search", headers={"X-RAG-Secret": "wrong"}, json={"query": "paging"}).status_code == 401


# --- semantic-only margin ---------------------------------------------------------------------------------
def _profile(top, rest, n=20):
    return [_row(f"v{i}", f"d{i}", text=f"Q{i}. distinct question text number {i}", _vscore=top if i == 0 else rest - i * 1e-4)
            for i in range(n)]


def test_flat_semantic_only_profile_is_not_evidence():
    """'hostel curfew at NIT Raipur' scored 0.831 against every paper header (rank 20: 0.823): close to everything,
    about nothing."""
    vec = _profile(0.8312, 0.8250)
    _, kept, dropped = hs.relevance_floor(None, [1.0], [], "text_index", vec, _settings())
    assert kept == [] and dropped == 20


def test_standout_semantic_match_is_kept():
    vec = _profile(0.8510, 0.8100)
    _, kept, _ = hs.relevance_floor(None, [1.0], [], "text_index", vec, _settings())
    assert [r["_id"] for r in kept] == ["v0"]


def test_margin_needs_a_full_candidate_list_and_is_skipped_with_keyword_evidence():
    short = _profile(0.84, 0.839, n=5)                      # few candidates (e.g. a narrow filter): floor only
    _, kept, _ = hs.relevance_floor(None, [1.0], [], "text_index", short, _settings())
    assert {r["_id"] for r in kept} == {r["_id"] for r in short}
    flat = _profile(0.8312, 0.8250)
    kw, kept, _ = hs.relevance_floor(None, [1.0], [_row("k", "kd", text="Q9. keyword hit")], "atlas_search", flat,
                                     _settings())
    assert [r["_id"] for r in kw] == ["k"] and len(kept) == 20   # keyword evidence: the margin rule does not apply
    _, kept, _ = hs.relevance_floor(None, [1.0], [], "text_index", flat, _settings(semantic_min_margin=0.0))
    assert len(kept) == 20

