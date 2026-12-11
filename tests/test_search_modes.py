import re

import mongomock
import pytest
from fastapi.testclient import TestClient
from pymongo import TEXT
from pymongo.errors import OperationFailure

import app.retrieval.hybrid_search as hybrid_search_module
import app.retrieval.keyword_search as keyword_search_module
from app.api import routes
from app.config.settings import Settings
from app.embeddings.gemini_embedder import EmbeddingQuotaError
from app.main import create_app
from app.vectorstore import index_manager, mongo_client
from app.vectorstore.mongo_client import CHUNKS, DOCUMENTS
from tests.conftest import SECRET


class NoQueryEmbedding:
    def embed_query(self, _query):
        raise AssertionError("keyword-only search must not call Gemini")


class AtlasFixtureCollection:
    def __init__(self, chunks):
        self.chunks = chunks

    def aggregate(self, pipeline):
        compound = pipeline[0]["$search"]["compound"]
        if "minimumShouldMatch" in compound:
            return self._relaxed(compound)
        # Every query term is a required clause over all searchable fields; a clause may list the
        # term's singular/plural forms, any of which matches.
        must = compound["must"]
        assert must and all(
            clause["text"]["path"] == keyword_search_module.SEARCH_FIELDS for clause in must
        )
        groups = [
            [q] if isinstance(q, str) else list(q)
            for q in (clause["text"]["query"] for clause in must)
        ]
        assert compound["filter"] == [{"equals": {"path": "approved", "value": True}}]
        assert any(
            clause.get("phrase", {}).get("path") == "file_name"
            and clause["phrase"]["score"]["boost"]["value"] > 1
            for clause in compound["should"]
        )

        phrase_query = next(
            clause["phrase"]["query"] for clause in compound["should"] if "phrase" in clause
        )
        phrase = " ".join(re.findall(r"[\w]+", phrase_query.casefold()))
        results = []
        for chunk in self.chunks:
            if chunk.get("approved") is not True:
                continue
            searchable = " ".join(
                str(chunk.get(field) or "")
                for field in ("text", "file_name", "document_name", "heading", "subject")
            ).casefold()
            if not all(any(term in searchable for term in group) for group in groups):
                continue
            filename = re.sub(
                r"\s+", " ",
                " ".join(re.findall(
                    r"[\w]+",
                    str(chunk.get("file_name") or chunk.get("document_name") or "").casefold(),
                )),
            )
            text = " ".join(
                re.findall(
                    r"[\w]+",
                    " ".join(str(chunk.get(field) or "") for field in ("text", "heading")).casefold(),
                )
            )
            chunk = dict(chunk)
            chunk["_kscore"] = (
                (20 if phrase and phrase in filename else 0)
                + (5 if phrase and phrase in text else 0)
            )
            results.append(chunk)
        return sorted(results, key=lambda row: row["_kscore"], reverse=True)

    def _relaxed(self, compound):
        # Emulates compound.should + minimumShouldMatch: count matching term clauses.
        assert compound["filter"] == [{"equals": {"path": "approved", "value": True}}]
        terms = [
            [q] if isinstance(q, str) else list(q)
            for q in (clause["text"]["query"] for clause in compound["should"])
        ]
        assert all(
            clause["text"]["path"] == keyword_search_module.SEARCH_FIELDS
            for clause in compound["should"]
        )
        results = []
        for chunk in self.chunks:
            if chunk.get("approved") is not True:
                continue
            words = set(re.findall(r"[\w]+", " ".join(
                str(chunk.get(field) or "")
                for field in ("text", "file_name", "document_name", "heading", "subject")
            ).casefold()))
            matched = sum(any(term in words for term in group) for group in terms)
            if matched >= compound["minimumShouldMatch"]:
                results.append(dict(chunk, _kscore=matched))
        return sorted(results, key=lambda row: row["_kscore"], reverse=True)


class AtlasFixtureDatabase:
    def __init__(self, chunks):
        self.collection = AtlasFixtureCollection(chunks)

    def __getitem__(self, name):
        assert name == CHUNKS
        return self.collection


def _approved_text_index(db):
    db[CHUNKS].create_index(
        [
            ("text", TEXT),
            ("file_name", TEXT),
            ("document_name", TEXT),
            ("heading", TEXT),
            ("subject", TEXT),
        ],
        name="text_fallback",
        default_language="none",
    )


def _disable_atlas_search(monkeypatch):
    def unavailable(*_args, **_kwargs):
        raise OperationFailure("Atlas Search index unavailable")

    monkeypatch.setattr(keyword_search_module, "_atlas_search", unavailable)

    def mongomock_text_fallback(db, query, limit, filters):
        assert filters["approved"] is True
        terms = [term.casefold() for term in query.split() if len(term) > 2]
        documents = db[CHUNKS].find(filters, {"embedding": 0})
        return [
            document
            for document in documents
            if all(
                term in (
                    document.get("text", "")
                    + " "
                    + document.get("file_name", "")
                    + " "
                    + document.get("document_name", "")
                    + " "
                    + document.get("heading", "")
                    + " "
                    + document.get("subject", "")
                ).casefold()
                for term in terms
            )
        ][:limit]

    monkeypatch.setattr(
        keyword_search_module, "_text_fallback", mongomock_text_fallback
    )


def test_keyword_only_search_uses_text_fallback_and_approved_filter(monkeypatch):
    db = mongomock.MongoClient()["keyword-only"]
    _approved_text_index(db)
    db[CHUNKS].insert_many(
        [
            {
                "_id": "approved",
                "document_id": "doc-approved",
                "file_name": "Applied Chemistry.pdf",
                "text": "Laboratory notes for first-year students.",
                "content_hash": "approved-hash",
                "approved": True,
            },
            {
                "_id": "pending",
                "document_id": "doc-pending",
                "file_name": "Pending Applied Chemistry.pdf",
                "text": "Unreviewed laboratory notes.",
                "content_hash": "pending-hash",
                "approved": False,
            },
        ]
    )
    _disable_atlas_search(monkeypatch)

    def vector_search_must_not_run(*_args, **_kwargs):
        raise AssertionError("keyword-only search must not run vector search")

    monkeypatch.setattr(
        hybrid_search_module, "vector_search", vector_search_must_not_run
    )
    result = hybrid_search_module.hybrid_search(
        db,
        NoQueryEmbedding(),
        "chemistry",
        settings=Settings(_env_file=None, vector_search_enabled=False),
    )

    assert result["retrieval"]["fusion"] == "keyword_only"
    assert result["retrieval"]["vector_hits"] == 0
    assert result["retrieval"]["keyword_engine"] == "text_index"
    assert [item["document_name"] for item in result["results"]] == [
        "Applied Chemistry.pdf"
    ]


def test_atlas_keyword_search_includes_filename_and_approved_filter():
    class Collection:
        def aggregate(self, pipeline):
            assert pipeline[0]["$search"]["index"] == "rag_text_index_v2"
            search = pipeline[0]["$search"]["compound"]
            # all terms required ("applied" AND "chemistry"), each over every searchable field;
            # a term also matches its plural/singular form
            assert [clause["text"]["query"] for clause in search["must"]] == [
                "applied", ["chemistry", "chemistries"]
            ]
            for clause in search["must"]:
                assert clause["text"]["path"] == [
                    "text", "file_name", "document_name", "heading", "subject"
                ]
            assert any(
                clause.get("phrase", {}).get("path") == "file_name"
                for clause in search["should"]
            )
            assert search["filter"] == [{"equals": {"path": "approved", "value": True}}]
            return [{"file_name": "Applied Chemistry.pdf", "approved": True}]

    class Database:
        def __getitem__(self, name):
            assert name == CHUNKS
            return Collection()

    results, engine = keyword_search_module.keyword_search(
        Database(),
        "Applied Chemistry",
        filters={"approved": False},
        index_name="rag_text_index_v2",
    )

    assert engine == "atlas_search"
    assert results == [{"file_name": "Applied Chemistry.pdf", "approved": True}]


@pytest.mark.parametrize(
    ("field", "query"),
    [
        ("text", "textmarker"),
        ("file_name", "filenamephrase"),
        ("document_name", "legacyphrase"),
        ("heading", "headingphrase"),
        ("subject", "subjectphrase"),
    ],
)
def test_text_fallback_searches_supported_fields_and_only_approved_chunks(
    monkeypatch, field, query
):
    db = mongomock.MongoClient()["text-field-search"]
    _approved_text_index(db)
    rows = []
    for approved, chunk_id in ((True, "approved"), (False, "unapproved")):
        row = {
            "_id": chunk_id,
            "text": "ordinary body",
            "file_name": "ordinary.pdf",
            "document_name": "ordinary legacy name",
            "heading": "ordinary heading",
            "subject": "ordinary subject",
            "approved": approved,
        }
        row[field] = f"{query} source"
        rows.append(row)
    db[CHUNKS].insert_many(rows)
    _disable_atlas_search(monkeypatch)

    results, engine = keyword_search_module.keyword_search(
        db, query, filters={"approved": False}
    )

    assert engine == "text_index"
    assert [row["_id"] for row in results] == ["approved"]


def _precision_fixtures():
    return [
        {
            "_id": "chemistry",
            "document_id": "chemistry-doc",
            "file_name": "Complete Applied Chemistry-1.pdf",
            "text": "Chapter II discusses molecular structures and gas analysis.",
            "heading": "Laboratory structures",
            "approved": True,
        },
        {
            "_id": "maths",
            "document_id": "maths-doc",
            "file_name": "Maths II U4.pdf",
            "text": "Matrices, equations, and integrals.",
            "approved": True,
        },
        {
            "_id": "data-structures",
            "document_id": "data-doc",
            "file_name": "Data Structures Notes.pdf",
            "text": "Trees, graphs, and algorithms.",
            "approved": True,
        },
        {
            "_id": "applied-body",
            "document_id": "applied-body-doc",
            "file_name": "Chemistry Reference.pdf",
            "text": "Applied Chemistry laboratory reference.",
            "approved": True,
        },
        {
            "_id": "orsat-chemistry",
            "document_id": "orsat-doc",
            "file_name": "Complete Applied Chemistry-1.pdf",
            "text": "Operation of the Orsat Gas Analyzer.",
            "page_number": 168,
            "approved": True,
        },
        {
            "_id": "orsat-ac",
            "document_id": "ac-doc",
            "file_name": "AC U2.pdf",
            "text": "Orsat Gas Analyzer experiment.",
            "page_number": 1,
            "approved": True,
        },
        {
            "_id": "unapproved-maths",
            "document_id": "unapproved-maths-doc",
            "file_name": "Maths II pending.pdf",
            "text": "Maths II notes.",
            "approved": False,
        },
    ]


@pytest.mark.parametrize(
    ("query", "expected_ids"),
    [
        ("Maths II", ["maths"]),
        ("Data Structures", ["data-structures"]),
        ("Applied Chemistry", ["chemistry", "orsat-chemistry", "applied-body"]),
        ("Orsat Gas Analyzer", ["orsat-chemistry", "orsat-ac"]),
    ],
)
def test_atlas_multiword_precision_and_approved_results(query, expected_ids):
    results, engine = keyword_search_module.keyword_search(
        AtlasFixtureDatabase(_precision_fixtures()),
        query,
        filters={"approved": False},
    )

    assert engine == "atlas_search"
    assert [row["_id"] for row in results] == expected_ids


def test_atlas_search_finds_subject_only_chunks_and_excludes_unapproved():
    chunks = [
        {
            "_id": "approved-subject",
            "file_name": "DS U4.pdf",
            "text": "Trees, graphs, and algorithms.",
            "heading": "Unit Four",
            "subject": "Data Structures",
            "approved": True,
        },
        {
            "_id": "unapproved-subject",
            "file_name": "DS U4 pending.pdf",
            "text": "Trees, graphs, and algorithms.",
            "heading": "Unit Four",
            "subject": "Data Structures",
            "approved": False,
        },
    ]

    results, engine = keyword_search_module.keyword_search(
        AtlasFixtureDatabase(chunks),
        "Data Structures",
        filters={"approved": False},
    )

    assert engine == "atlas_search"
    assert [row["_id"] for row in results] == ["approved-subject"]


def test_text_fallback_finds_subject_only_chunks_and_excludes_unapproved(monkeypatch):
    db = mongomock.MongoClient()["text-subject-search"]
    _approved_text_index(db)
    db[CHUNKS].insert_many(
        [
            {
                "_id": "approved-subject",
                "file_name": "DS U4.pdf",
                "text": "Trees, graphs, and algorithms.",
                "document_name": "DS U4.pdf",
                "heading": "Unit Four",
                "subject": "Data Structures",
                "approved": True,
            },
            {
                "_id": "unapproved-subject",
                "file_name": "DS U4 pending.pdf",
                "text": "Trees, graphs, and algorithms.",
                "document_name": "DS U4 pending.pdf",
                "heading": "Unit Four",
                "subject": "Data Structures",
                "approved": False,
            },
        ]
    )
    _disable_atlas_search(monkeypatch)

    results, engine = keyword_search_module.keyword_search(
        db, "Data Structures", filters={"approved": False}
    )

    assert engine == "text_index"
    assert [row["_id"] for row in results] == ["approved-subject"]


def test_atlas_prioritizes_exact_filename_phrase():
    results, _engine = keyword_search_module.keyword_search(
        AtlasFixtureDatabase(_precision_fixtures()),
        "Applied Chemistry",
    )

    assert results[0]["_id"] == "chemistry"


def test_text_fallback_uses_phrase_query_and_prioritizes_filename_match():
    class Cursor:
        def sort(self, _sort):
            return self

        def limit(self, _limit):
            return self

        def __iter__(self):
            return iter(
                [
                    {"_id": "body", "file_name": "Other Notes.pdf"},
                    {"_id": "filename", "file_name": "Applied Chemistry.pdf"},
                ]
            )

    class Collection:
        def find(self, query, _projection):
            assert query["$text"]["$search"] == '"Applied Chemistry"'
            assert query["approved"] is True
            return Cursor()

    class Database:
        def __getitem__(self, name):
            assert name == CHUNKS
            return Collection()

    results = keyword_search_module._text_fallback(
        Database(), "Applied Chemistry", 5, {"approved": True}
    )

    assert [row["_id"] for row in results] == ["filename", "body"]


def test_atlas_zero_hits_fall_back_to_approved_text_search(monkeypatch, caplog):
    db = mongomock.MongoClient()["atlas-zero-hits"]
    monkeypatch.setattr(keyword_search_module, "_atlas_search", lambda *_args, **_kwargs: [])

    def fallback(_db, _query, _limit, filters):
        assert filters["approved"] is True
        return [{"_id": "approved", "approved": True}]

    monkeypatch.setattr(keyword_search_module, "_text_fallback", fallback)

    results, engine = keyword_search_module.keyword_search(
        db, "Applied Chemistry", filters={"approved": False}
    )

    assert engine == "text_index"
    assert results == [{"_id": "approved", "approved": True}]
    assert "Atlas Search returned zero hits" in caplog.text


def test_hybrid_search_uses_configured_atlas_index_without_vector_search(monkeypatch):
    observed = {}

    def search(_db, _query, limit, filters, index_name):
        observed["index_name"] = index_name
        assert filters["approved"] is True
        return (
            [{
                "_id": "chemistry",
                "document_id": "chemistry-doc",
                "file_name": "Applied Chemistry.pdf",
                "text": "Laboratory notes",
                "_rrf": 1.0,
            }],
            "atlas_search",
        )

    monkeypatch.setattr(hybrid_search_module, "keyword_search", search)
    result = hybrid_search_module.hybrid_search(
        mongomock.MongoClient()["configured-index"],
        NoQueryEmbedding(),
        "Applied Chemistry",
        settings=Settings(
            _env_file=None,
            vector_search_enabled=False,
            rag_text_search_index_name="rag_text_index_v2",
        ),
    )

    assert observed["index_name"] == "rag_text_index_v2"
    assert result["retrieval"]["vector_hits"] == 0
    assert result["retrieval"]["fusion"] == "keyword_only"
    assert result["results"][0]["document_name"] == "Applied Chemistry.pdf"


def test_text_index_definition_includes_current_and_legacy_filename_fields():
    fields = index_manager.text_index_definition()["mappings"]["fields"]

    assert fields["file_name"]["type"] == "string"
    assert fields["document_name"]["type"] == "string"
    assert fields["heading"]["type"] == "string"
    assert fields["subject"] == {
        "type": "string",
        "analyzer": "lucene.standard",
    }


def test_existing_atlas_indexes_are_not_replaced_for_subject_migration(monkeypatch):
    monkeypatch.setattr(
        index_manager,
        "list_search_indexes",
        lambda _db: {
            index_manager.VECTOR_INDEX_NAME: {},
            index_manager.TEXT_INDEX_NAME: {},
        },
    )

    class Database:
        def __getitem__(self, _name):
            raise AssertionError("existing Atlas indexes must not be modified")

    report = index_manager.create_search_indexes(Database())

    assert "not modified" in report[index_manager.TEXT_INDEX_NAME]
    assert "subject" in report[index_manager.TEXT_INDEX_NAME]


def test_init_collections_creates_text_fallback_index_with_subject():
    db = mongomock.MongoClient()["text-index-with-subject"]

    mongo_client.init_collections(db)

    key = db[CHUNKS].index_information()["text_fallback"]["key"]
    assert key == [
        ("text", TEXT),
        ("file_name", TEXT),
        ("document_name", TEXT),
        ("heading", TEXT),
        ("subject", TEXT),
    ]


def test_init_collections_preserves_legacy_text_fallback_index(caplog):
    db = mongomock.MongoClient()["legacy-text-index"]
    db[CHUNKS].create_index(
        [("text", TEXT), ("document_name", TEXT)],
        name="text_fallback",
        default_language="none",
    )

    mongo_client.init_collections(db)

    key = db[CHUNKS].index_information()["text_fallback"]["key"]
    assert key == [("text", TEXT), ("document_name", TEXT)]
    assert "leaving it unchanged" in caplog.text


def test_search_without_approved_chunks_returns_clear_error_without_embedding():
    db = mongomock.MongoClient()["no-approved-chunks"]
    app = create_app()
    app.dependency_overrides[routes.get_database] = lambda: db
    app.dependency_overrides[routes.get_settings] = lambda: Settings(
        _env_file=None,
        rag_service_secret=SECRET,
        vector_search_enabled=False,
    )
    app.dependency_overrides[routes.get_embedder] = lambda: NoQueryEmbedding()

    response = TestClient(app).post(
        "/search",
        headers={"X-RAG-Secret": SECRET},
        json={"query": "attendance rules"},
    )

    assert response.status_code == 503
    assert "No approved knowledge chunks" in response.json()["detail"]


def test_daily_embedding_quota_maps_to_retry_response(monkeypatch):
    db = mongomock.MongoClient()["quota-error"]
    db[CHUNKS].insert_one({"_id": "approved", "approved": True})
    app = create_app()
    app.dependency_overrides[routes.get_database] = lambda: db
    app.dependency_overrides[routes.get_settings] = lambda: Settings(
        _env_file=None,
        rag_service_secret=SECRET,
        vector_search_enabled=True,
    )
    app.dependency_overrides[routes.get_embedder] = lambda: NoQueryEmbedding()

    def hit_quota(*_args, **_kwargs):
        raise EmbeddingQuotaError("daily quota", retry_after=7)

    monkeypatch.setattr(routes, "hybrid_search", hit_quota)
    response = TestClient(app).post(
        "/search",
        headers={"X-RAG-Secret": SECRET},
        json={"query": "attendance rules"},
    )

    assert response.status_code == 429
    assert response.headers["retry-after"] == "7"
    assert "daily embedding quota" in response.json()["detail"]


def test_admin_approval_enables_keyword_search_in_isolated_database(monkeypatch):
    db = mongomock.MongoClient()["approved-keyword-search"]
    _approved_text_index(db)
    db[DOCUMENTS].insert_one(
        {
            "file_id": "attendance-doc",
            "file_name": "Attendance Guide.pdf",
            "mime_type": "application/pdf",
            "status": "indexed",
            "approved": False,
        }
    )
    db[CHUNKS].insert_many(
        [
            {
                "_id": "attendance-approved-after-review",
                "document_id": "attendance-doc",
                "document_name": "Attendance Guide.pdf",
                "file_name": "Attendance Guide.pdf",
                "text": "Attendance requires seventy five percent.",
                "content_hash": "attendance-hash",
                "page_number": 2,
                "approved": False,
            },
            {
                "_id": "other-pending",
                "document_id": "other-doc",
                "document_name": "Other Pending.pdf",
                "file_name": "Other Pending.pdf",
                "text": "Attendance has a sixty percent requirement.",
                "content_hash": "other-hash",
                "approved": False,
            },
        ]
    )
    _disable_atlas_search(monkeypatch)

    app = create_app()
    app.dependency_overrides[routes.get_database] = lambda: db
    app.dependency_overrides[routes.get_settings] = lambda: Settings(
        _env_file=None,
        rag_service_secret=SECRET,
        vector_search_enabled=False,
    )
    app.dependency_overrides[routes.get_embedder] = lambda: NoQueryEmbedding()
    client = TestClient(app)
    headers = {"X-RAG-Secret": SECRET}

    approval = client.patch(
        "/documents/attendance-doc/approval",
        headers=headers,
        json={"approved": True},
    )
    search = client.post(
        "/search",
        headers=headers,
        json={"query": "attendance"},
    )

    assert approval.status_code == 200
    assert search.status_code == 200
    assert [item["document_name"] for item in search.json()["results"]] == [
        "Attendance Guide.pdf"
    ]
    assert search.json()["retrieval"]["fusion"] == "keyword_only"


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("Data Structures ke important topics batao", "Data Structures"),
        # PYQ-only corpus: "first year" / "PYQ" / branch words rank via hints, not all-terms matching
        ("Maths II ke first year PYQ batao", "Maths II"),
        ("DBMS kya hai", "database management"),     # papers spell the subject out; "DBMS" is in no chunk
        ("ME branch syllabus", "syllabus"),
        ("batao", "batao"),
    ],
)
def test_keyword_query_drops_conversational_filler(query, expected):
    assert keyword_search_module.keyword_query(query) == expected


def test_atlas_finds_hinglish_subject_query_with_all_terms_precision(monkeypatch):
    chunks = _precision_fixtures() + [
        {
            "_id": "ds-u4",
            "document_id": "ds-u4-doc",
            "file_name": "DS U4.pdf",
            "text": "Graph Traversal",
            "subject": "Data Structures",
            "page_number": 8,
            "approved": True,
        },
    ]
    monkeypatch.setattr(
        keyword_search_module,
        "_text_fallback",
        lambda *_args, **_kwargs: pytest.fail("Atlas hits must not need the text fallback"),
    )

    results, engine = keyword_search_module.keyword_search(
        AtlasFixtureDatabase(chunks),
        "Data Structures ke important topics batao",
    )

    assert engine == "atlas_search"
    assert {row["_id"] for row in results} == {"data-structures", "ds-u4"}
    assert "chemistry" not in {row["_id"] for row in results}


def test_text_fallback_receives_filler_free_query(monkeypatch):
    monkeypatch.setattr(keyword_search_module, "_atlas_search", lambda *_args, **_kwargs: [])
    observed = {}

    def fallback(_db, query, _limit, _filters):
        observed["query"] = query
        return []

    monkeypatch.setattr(keyword_search_module, "_text_fallback", fallback)
    keyword_search_module.keyword_search(None, "Data Structures ke important topics batao")

    assert observed["query"] == "Data Structures"


# Mirrors the production DS U4.pdf chunks: nine short topic headings, subject metadata only.
DS_U4_PAGES = [
    (1, "Trees Binary Tree"),
    (2, "Expression Tree"),
    (3, "Array Representation of Binary Tree"),
    (4, "Linked List Representation of Binary Tree Tree Traversal"),
    (5, "Binary Search Tree"),
    (6, "Graphs Sequential Representation"),
    (8, "Graph Traversal"),
    (9, "Hashing"),
    (11, "Value stores at next free slot."),
]


def _ds_u4_chunks():
    # Stored out of page order to prove the final ordering is not an accident of insertion.
    order = [8, 0, 6, 3, 1, 7, 5, 2, 4]
    return [
        {
            "_id": f"ds-{index}",
            "document_id": "ds-u4-doc",
            "file_name": "DS U4.pdf",
            "text": DS_U4_PAGES[index][1],
            "page_number": DS_U4_PAGES[index][0],
            "chunk_index": index,
            "content_hash": f"ds-hash-{index}",
            "subject": "Data Structures",
            "study_year": 1,
            "approved": True,
        }
        for index in order
    ]


def _hybrid(db, query, top_k):
    return hybrid_search_module.hybrid_search(
        db,
        NoQueryEmbedding(),
        query,
        top_k=top_k,
        settings=Settings(
            _env_file=None,
            vector_search_enabled=False,
            rag_text_search_index_name="rag_text_index_v2",
        ),
    )


def test_hinglish_subject_query_returns_all_relevant_chunks_from_single_document():
    chunks = _ds_u4_chunks() + _precision_fixtures() + [
        dict(_ds_u4_chunks()[0], _id="ds-unapproved", approved=False, content_hash="x"),
    ]
    result = _hybrid(
        AtlasFixtureDatabase(chunks), "Data Structures ke important topics batao", top_k=10
    )

    ids = [row["chunk_id"] for row in result["results"]]
    assert result["retrieval"]["keyword_engine"] == "atlas_search"
    assert result["retrieval"]["keyword_hits"] == 10
    # Previously the per-document cap kept only 3 of the 9 approved DS U4 chunks.
    assert len(ids) == 10
    assert "ds-unapproved" not in ids
    assert not {"chemistry", "maths", "orsat-chemistry"} & set(ids)
    # The exact filename phrase match ranks its document first; DS U4 follows in page order.
    assert ids[0] == "data-structures"
    ds_rows = result["results"][1:]
    assert {row["document_name"] for row in ds_rows} == {"DS U4.pdf"}
    assert [row["page_number"] for row in ds_rows] == [1, 2, 3, 4, 5, 6, 8, 9, 11]
    assert all(row["metadata"]["subject"] == "Data Structures" for row in ds_rows)


def test_default_top_k_still_limits_results():
    result = _hybrid(AtlasFixtureDatabase(_ds_u4_chunks()), "Data Structures", top_k=5)

    assert len(result["results"]) == 5


def test_selection_keeps_document_diversity_before_backfilling():
    rows = [
        {"_id": f"a{i}", "document_id": "a", "content_hash": f"a{i}"} for i in range(5)
    ] + [
        {"_id": "b0", "document_id": "b", "content_hash": "b0"},
        {"_id": "dup", "document_id": "c", "content_hash": "a0"},
    ]

    assert [r["_id"] for r in hybrid_search_module.select_results(rows, 4)] == [
        "a0", "a1", "a2", "b0"
    ]
    assert [r["_id"] for r in hybrid_search_module.select_results(rows, 10)] == [
        "a0", "a1", "a2", "b0", "a3", "a4"
    ]


def test_reading_order_groups_by_best_document_then_page():
    rows = [
        {"_id": 1, "document_id": "b", "page_number": 7},
        {"_id": 2, "document_id": "a", "page_number": 3},
        {"_id": 3, "document_id": "b", "page_number": 2},
        {"_id": 4, "document_id": "a", "page_number": None, "chunk_index": 0},
    ]

    assert [r["_id"] for r in hybrid_search_module.order_for_reading(rows)] == [3, 1, 2, 4]


def test_questions_about_the_notes_match_strictly_after_filler_removal():
    query = "What is covered about the Orsat Gas Analyzer in the Applied Chemistry notes?"

    results, engine = keyword_search_module.keyword_search(
        AtlasFixtureDatabase(_precision_fixtures()), query
    )

    assert keyword_search_module.keyword_query(query) == "Orsat Gas Analyzer Applied Chemistry"
    assert engine == "atlas_search"
    assert [row["_id"] for row in results] == ["orsat-chemistry"]


def test_relaxed_pass_finds_long_questions_with_extra_words():
    query = "Explain the Orsat Gas Analyzer experiment procedure in Applied Chemistry"
    chunks = _precision_fixtures() + [
        dict(_precision_fixtures()[4], _id="orsat-unapproved", approved=False),
    ]

    results, engine = keyword_search_module.keyword_search(AtlasFixtureDatabase(chunks), query)

    # Strict all-terms matching fails on "procedure"; the relaxed pass needs 5 of 7 terms, so
    # only the approved chunk with both "Orsat Gas Analyzer" and "Applied Chemistry" qualifies
    # (AC U2 matches 4: orsat, gas, analyzer, experiment).
    assert engine == "atlas_search_relaxed"
    assert [row["_id"] for row in results] == ["orsat-chemistry"]


def test_relaxed_pass_never_runs_for_short_queries_and_keeps_strict_precision(monkeypatch):
    calls = []
    real = keyword_search_module._atlas_search_relaxed

    def spy(*args, **kwargs):
        calls.append(args[1])
        return real(*args, **kwargs)

    monkeypatch.setattr(keyword_search_module, "_atlas_search_relaxed", spy)
    monkeypatch.setattr(keyword_search_module, "_text_fallback", lambda *_a, **_k: [])

    results, engine = keyword_search_module.keyword_search(
        AtlasFixtureDatabase(_precision_fixtures()), "Data Structures"
    )
    assert engine == "atlas_search"
    assert [row["_id"] for row in results] == ["data-structures"]
    assert calls == []

    # Two-term misses fall straight through: "structures" alone must not match chemistry.
    results, engine = keyword_search_module.keyword_search(
        AtlasFixtureDatabase(_precision_fixtures()), "Quantum Structures"
    )
    assert results == [] and engine == "text_index"


def test_relaxed_pass_does_not_match_unrelated_college_facts(monkeypatch):
    monkeypatch.setattr(keyword_search_module, "_text_fallback", lambda *_a, **_k: [])
    chunks = _precision_fixtures() + [{
        "_id": "raipur-notice",
        "file_name": "Notice.pdf",
        "text": "NIT Raipur exam notice for 2027.",
        "approved": True,
    }]

    results, engine = keyword_search_module.keyword_search(
        AtlasFixtureDatabase(chunks), "NIT Raipur hostel fee 2027 kitni hai"
    )

    # 5 terms remain (nit raipur hostel fee 2027); the notice matches only 3 of the 4 needed.
    assert results == []
    assert engine == "text_index"


def test_relaxed_minimum_match_is_two_thirds():
    assert [keyword_search_module.relaxed_minimum_match(n) for n in (3, 4, 5, 6, 9)] == [
        2, 3, 4, 4, 6
    ]


def test_relaxed_pass_failure_falls_back_to_text_index(monkeypatch):
    monkeypatch.setattr(keyword_search_module, "_atlas_search", lambda *_a, **_k: [])

    def broken(*_a, **_k):
        raise OperationFailure("relaxed unavailable")

    monkeypatch.setattr(keyword_search_module, "_atlas_search_relaxed", broken)
    monkeypatch.setattr(
        keyword_search_module, "_text_fallback", lambda *_a, **_k: [{"_id": "fallback"}]
    )

    results, engine = keyword_search_module.keyword_search(None, "Orsat Gas Analyzer notes")
    assert engine == "text_index"
    assert results == [{"_id": "fallback"}]


def test_hinglish_followup_retrieves_the_referenced_chunk_through_history():
    result = hybrid_search_module.hybrid_search(
        AtlasFixtureDatabase(_ds_u4_chunks() + _precision_fixtures()),
        NoQueryEmbedding(),
        "aur Graph Traversal ke baare mein notes kya kehte hain?",
        top_k=5,
        history=["Data Structures ke important topics batao"],
        settings=Settings(_env_file=None, vector_search_enabled=False),
    )

    assert result["retrieval"]["keyword_engine"] == "atlas_search"
    assert [(r["document_name"], r["page_number"]) for r in result["results"]] == [
        ("DS U4.pdf", 8)
    ]
