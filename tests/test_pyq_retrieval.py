"""PYQ-corpus retrieval: corpus-generic words must not drive matching, and the optional vector
leg must degrade to keyword-only search instead of failing."""
import pytest
from pymongo.errors import OperationFailure

import app.retrieval.hybrid_search as hybrid_search_module
import app.retrieval.keyword_search as keyword_search_module
from app.config.settings import Settings
from app.embeddings.gemini_embedder import EmbeddingQuotaError, EmbeddingRateLimitError
from tests.test_search_modes import AtlasFixtureCollection, AtlasFixtureDatabase, NoQueryEmbedding


class _EmptyCursor(list):
    def sort(self, *_a, **_k):
        return self

    def limit(self, *_a, **_k):
        return self


class _FixtureWithTextFallback(AtlasFixtureCollection):
    def find(self, *_a, **_k):           # MongoDB $text fallback: nothing matches either
        return _EmptyCursor()


class _Db(AtlasFixtureDatabase):
    def __init__(self, chunks):
        self.collection = _FixtureWithTextFallback(chunks)


def _pyq_chunks():
    return [
        {"_id": "rock", "document_id": "rock-doc", "file_name": "Rock Mechanics endsem.pdf",
         "text": "Rock Mechanics. Q1 Explain Mohr circle and triaxial compression test of rock.",
         "branch": "MINING", "semester": 5, "page_number": 1, "chunk_index": 0, "approved": True},
        {"_id": "materials", "document_id": "materials-doc",
         "file_name": "Question Paper - Engineering Materials.pdf",
         "text": "Previous year question paper. Answer all questions. Q1 Explain crystal structure.",
         "branch": "MINING", "semester": 3, "page_number": 1, "chunk_index": 0, "approved": True},
        {"_id": "dbms", "document_id": "dbms-doc", "file_name": "IT 4th sem mid sem.pdf",
         "text": "Database Management Systems (DBMS). Q2 Explain normalization up to BCNF with example.",
         "branch": "IT", "semester": 4, "page_number": 2, "chunk_index": 1, "approved": True},
        {"_id": "unapproved", "document_id": "x-doc", "file_name": "Rock Mechanics draft.pdf",
         "text": "Rock Mechanics draft", "page_number": 1, "chunk_index": 0, "approved": False},
    ]


@pytest.mark.parametrize("query, expected", [
    ("Rock Mechanics PYQ", "Rock Mechanics"),
    ("5th sem Mining Rock Mechanics previous year question paper", "Mining Rock Mechanics"),
    ("CSE DBMS end sem PYQs", "database management"),
    ("Thermodynamics ke pichle saal ke sawal dikhao", "Thermodynamics"),
    ("last year ka Strata Control paper", "Strata Control"),
    ("Newton's second law", "Newton s second law"),          # "second" kept outside "second year"
    ("Maths II ke first year PYQ batao", "Maths II"),          # roman numeral kept
    ("PYQ", "PYQ"),                                            # nothing left -> original query
    # subject abbreviations expand to the corpus spelling
    ("DBMS normalization PYQ", "database management normalization"),
    ("OS deadlock questions", "operating deadlock"),
    ("MD mid sem 5th sem mechanical", "machine design mechanical"),
    ("CN routing algorithms", "computer networks routing algorithms"),
    ("What do the uploaded Data Structures documents say about binary trees?", "Data Structures binary trees"),
    ("AI and ML end sem", "AI ML"),                            # ambiguous abbreviations untouched
])
def test_keyword_query_ignores_corpus_generic_words(query, expected):
    assert keyword_search_module.keyword_query(query) == expected


def test_pyq_query_matches_the_subject_not_papers_with_generic_words():
    result = hybrid_search_module.hybrid_search(
        _Db(_pyq_chunks()), NoQueryEmbedding(), "Rock Mechanics PYQ", top_k=5,
        settings=Settings(_env_file=None, vector_search_enabled=False))
    assert [r["chunk_id"] for r in result["results"]] == ["rock"]
    assert result["results"][0]["page_number"] == 1


def test_branch_semester_subject_query_ranks_the_matching_paper():
    result = hybrid_search_module.hybrid_search(
        _Db(_pyq_chunks()), NoQueryEmbedding(), "IT 4th sem DBMS normalization PYQ", top_k=5,
        settings=Settings(_env_file=None, vector_search_enabled=False))
    assert [r["chunk_id"] for r in result["results"]] == ["dbms"]


def test_college_query_without_a_matching_document_returns_nothing():
    result = hybrid_search_module.hybrid_search(
        _Db(_pyq_chunks()), NoQueryEmbedding(), "Quantum chromodynamics previous year questions",
        top_k=5, settings=Settings(_env_file=None, vector_search_enabled=False))
    assert result["results"] == []


class _FailingEmbedder:
    def __init__(self, exc):
        self.exc = exc

    def embed_query(self, _q):
        raise self.exc


@pytest.mark.parametrize("exc", [
    EmbeddingQuotaError("daily quota", retry_after=7),
    EmbeddingRateLimitError("rate limited"),
    ConnectionResetError("[WinError 10054] connection reset"),
])
def test_vector_leg_failure_degrades_to_keyword_results(exc):
    result = hybrid_search_module.hybrid_search(
        _Db(_pyq_chunks()), _FailingEmbedder(exc), "Rock Mechanics PYQ", top_k=5,
        settings=Settings(_env_file=None, vector_search_enabled=True))
    assert [r["chunk_id"] for r in result["results"]] == ["rock"]
    assert result["retrieval"]["fusion"] == f"keyword_only (vector unavailable: {type(exc).__name__})"


def test_missing_vector_index_degrades_to_keyword_results(monkeypatch):
    class _Embedder:
        def embed_query(self, _q):
            return [0.1] * 768

    def no_index(*_a, **_k):
        raise OperationFailure("index not found")

    monkeypatch.setattr(hybrid_search_module, "vector_search", no_index)
    result = hybrid_search_module.hybrid_search(
        _Db(_pyq_chunks()), _Embedder(), "Rock Mechanics PYQ", top_k=5,
        settings=Settings(_env_file=None, vector_search_enabled=True))
    assert [r["chunk_id"] for r in result["results"]] == ["rock"]
    assert result["retrieval"]["fusion"].startswith("keyword_only (vector unavailable")
