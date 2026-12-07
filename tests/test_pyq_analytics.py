"""PYQ analytics: paper reconstruction, copy merging, repeat detection, topics, catalogue, filters,
endpoints and cache. Synthetic fixtures only: no MongoDB, no Gemini, no network."""
import threading
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.analytics import analysis
from app.analytics.catalog import match_header, resolve_query
from app.analytics.extract import read_session, split_questions
from app.analytics.index import AnalyticsCache, build_index
from tests.conftest import SECRET


def doc(fid, path, approved=True):
    return {"file_id": fid, "file_name": path.split("/")[-1], "source_path": path, "approved": approved,
            "status": "indexed", "updated_at": "2026-01-01"}


def chunk(fid, page, text, idx=0, approved=True):
    return {"file_id": fid, "page_number": page, "chunk_index": idx, "text": text, "approved": approved}


def header(subject, session, exam="End", code="IT101025IT", branch="CSE/IT/ECE", sem="First"):
    return (f"NATIONAL INSTITUTE OF TECHNOLOGY RAIPUR B.Tech. ({sem} Semester) {exam} Semester Examination, "
            f"{session} Branch: {branch} Subject: {subject} (Code: {code}) Max. Marks: 50 "
            f"Note: All questions are compulsory. ")


Q_SPARSE = "Q.1 Explain the representation of a sparse matrix in memory with a suitable example. [5] "
Q_LIST = "Q.2 Write an algorithm to insert a new node at the end of a singly linked list. [5] "
Q_STACK = "Q.3 Convert the infix expression A+B*C-D/E into postfix form using a stack. [5] "
Q_HANOI = "Q.4 Write a recursive program to solve the Tower of Hanoi problem for three disks. [5] "
Q_QUEUE = "Q.5 Explain how a circular queue overcomes the limitation of a linear queue array. [5] "
FILLER = "Q.6 Describe the working of bubble sort and trace it on the list 77 33 44 11 88. [5] "


def ds_paper(session, exam="End", extra="", code="IT101025IT"):
    return header("Data Structure", session, exam, code) + Q_SPARSE + Q_LIST + Q_STACK + FILLER + extra


# ---- extraction ------------------------------------------------------------------------------------
def test_split_questions_drops_instructions_and_headers_and_keeps_numbers():
    units = split_questions(header("Data Structure", "Autumn 2022") + Q_SPARSE + Q_LIST
                            + "Q.3 Attempt any two parts. Assume missing data suitably. ")
    assert [u["number"] for u in units] == ["Q1", "Q2"]
    assert units[0]["text"].startswith("Explain the representation of a sparse matrix")
    assert "[5]" not in units[0]["text"]


def test_subparts_get_parent_number_and_context_fragments_are_uncertain():
    units = split_questions("Q.2 (a) Find the parity check matrix of this code. "
                            "(b) Derive the expression for the channel capacity of a binary symmetric channel. ")
    assert units[0]["number"] == "Q2(a)" and units[0]["uncertain"] is True
    assert units[1]["number"] == "Q2(b)" and units[1]["uncertain"] is False


def test_session_reading():
    assert read_session("End Semester Examination, Nov-Dec 2022")["term"] == "Autumn 2022"
    assert read_session("Mid Semester Examination, Spring 2026")["term"] == "Spring 2026"
    assert read_session("B.Tech. End Semester Examination, Fall 2022")["term"] == "Autumn 2022"
    assert read_session("Examination 10th Jan., 2021")["term"] == "Spring 2021"
    assert read_session("December 202° Subject: Physics I") is None          # unreadable year stays unknown


# ---- catalogue ----------------------------------------------------------------------------------------
def test_catalogue_merges_ocr_variants_but_not_different_subjects():
    assert match_header("Applicd Chemistry").name == "Applied Chemistry"
    assert match_header("Special Stee").name == "Special Steels & Alloys"
    assert match_header("Mluid Mechanics").name == "Fluid Mechanics"
    assert match_header("Physics I").name == "Physics I"
    assert match_header("Physics II").name == "Physics II"
    assert match_header("Applied Physics").name == "Applied Physics"
    assert match_header("Physics of Materials").name == "Physics of Materials"
    assert match_header("tech") is None and match_header("questions from are compulsory") is None


def test_query_resolution_aliases_abbreviations_typos_and_absent_subjects():
    assert resolve_query("Sem 7 IT distributed systums pyqs?")["subject"] == "Distributed Systems"
    assert resolve_query("Sem 7 IT distributed systums pyqs?")["absent"] is True
    assert resolve_query("Which DS topics should I prepare first?")["subject"] == "Data Structures"
    assert resolve_query("dbms normalization papers")["subject"] == "Database Management Systems"
    assert resolve_query("HMT ke important sawal")["subject"] == "Heat & Mass Transfer"
    assert resolve_query("Rock mechanix pyqs")["subject"] == "Rock Mechanics"
    assert resolve_query("oops I made a mistake")["subject"] is None              # word-like abbreviation
    assert resolve_query("ds and algo")["subject"] is None                        # two letters need capitals
    assert resolve_query("any other subject pyqs?")["subject"] is None            # generic words never match
    physics = resolve_query("physics papers")
    assert physics["match"] == "family" and "Physics II" in physics["candidates"]


# ---- paper reconstruction and copies -----------------------------------------------------------------
def _index(docs, chunks):
    return build_index(docs, chunks)


def test_multiple_papers_inside_one_file_are_separate_papers():
    d = doc("f1", "1ST YEAR/PYQs/compilation.pdf")
    ix = _index([d], [chunk("f1", 1, ds_paper("Autumn 2022")),
                      chunk("f1", 2, header("Computer Programming", "Spring 2023", "Mid", "CS101010CS")
                            + "Q.1 Explain function overloading in C++ with a suitable example program. [5] "
                            + "Q.2 Write a C++ program to create a class Circle with a radius data member. [5] ")])
    subjects = sorted((p.subject, p.term, p.exam_type) for p in ix.papers.values())
    assert subjects == [("Computer Programming", "Spring 2023", "mid"), ("Data Structures", "Autumn 2022", "end")]


def test_duplicate_paper_in_standalone_and_compilation_is_counted_once():
    docs = [doc("a", "1ST YEAR/Data Structures/DS end 2022.pdf"), doc("b", "1ST YEAR/PYQs/all papers.pdf")]
    chunks = [chunk("a", 1, ds_paper("Nov 2022")),
              chunk("b", 4, ds_paper("Nov 2022")),
              chunk("b", 5, header("Physics I", "Nov 2022", code="PH101005PH")
                    + "Q.1 Derive the Lorentz transformation equations from the postulates of relativity. [5] ")]
    ix = _index(docs, chunks)
    ds = [p for p in ix.papers.values() if p.subject == "Data Structures"]
    assert len(ds) == 1 and ds[0].copies_merged == 1
    assert sorted(s["file_name"] for s in ds[0].sources) == ["DS end 2022.pdf", "all papers.pdf"]
    assert ix.exact == []                                        # a copy is not a repeat
    assert analysis.subjects(ix, {})["subjects"][0]["papers"] == 1


def test_exact_repeat_across_sessions_with_citations():
    docs = [doc("a", "1ST YEAR/x/2022.pdf"), doc("b", "1ST YEAR/x/2023.pdf")]
    ix = _index(docs, [chunk("a", 3, ds_paper("Autumn 2022")),
                       chunk("b", 7, header("Data Structure", "Autumn 2023") + Q_SPARSE + Q_HANOI + Q_QUEUE)])
    assert len(ix.exact) == 1
    row = ix.exact[0]
    assert row["text"].startswith("Explain the representation of a sparse matrix")
    assert [o[0] for o in row["occasions"]] == ["Autumn 2022", "Autumn 2023"]
    assert {(c["file_name"], c["page"]) for c in row["citations"]} == {("2022.pdf", 3), ("2023.pdf", 7)}


def test_same_question_twice_in_one_session_does_not_inflate_repeats():
    docs = [doc("a", "1ST YEAR/x/a.pdf"), doc("b", "1ST YEAR/x/b.pdf")]
    ix = _index(docs, [chunk("a", 1, ds_paper("Autumn 2022", code="IT101025IT")),
                       chunk("b", 1, header("Data Structure", "Autumn 2022", code="IT101099IT") + Q_SPARSE + Q_HANOI)])
    assert ix.exact == []


def test_mid_and_end_of_one_session_count_only_when_the_papers_are_different():
    docs = [doc("a", "1ST YEAR/x/mid.pdf"), doc("b", "1ST YEAR/x/end.pdf")]
    genuine = _index(docs, [chunk("a", 1, header("Data Structure", "Autumn 2022", "Mid") + Q_SPARSE + Q_HANOI),
                            chunk("b", 1, header("Data Structure", "Autumn 2022", "End") + Q_SPARSE + Q_QUEUE)])
    assert len(genuine.exact) == 1
    assert sorted(e for _, e in genuine.exact[0]["occasions"]) == ["end", "mid"]


def test_changed_values_are_reported_separately():
    a = "Q.1 Calculate the hardness of a water sample containing 120 mg of CaCO3 per litre of solution. [5] "
    b = "Q.1 Calculate the hardness of a water sample containing 250 mg of CaCO3 per litre of solution. [5] "
    docs = [doc("a", "1ST YEAR/c/2022.pdf"), doc("b", "1ST YEAR/c/2024.pdf")]
    ix = _index(docs, [chunk("a", 1, header("Applied Chemistry", "May 2022", code="CY101007CY") + a),
                       chunk("b", 1, header("Applied Chemistry", "May 2024", code="CY101007CY") + b)])
    assert ix.exact == [] and len(ix.changed) == 1
    assert len(ix.changed[0]["texts"]) == 2


def test_near_repeat_is_conservative_and_similar_words_different_meaning_is_not_matched():
    reworded = "Q.1 Explain the memory representation of a sparse matrix with one suitable example. [5] "
    different = "Q.2 Write an algorithm to delete a node from the end of a doubly linked list. [5] "
    docs = [doc("a", "1ST YEAR/x/2022.pdf"), doc("b", "1ST YEAR/x/2025.pdf")]
    ix = _index(docs, [chunk("a", 1, ds_paper("Autumn 2022")),
                       chunk("b", 1, header("Data Structure", "Autumn 2025") + reworded + different + Q_HANOI)])
    assert ix.exact == []
    assert any("sparse matrix" in n["a"]["text"] and "sparse matrix" in n["b"]["text"] for n in ix.near)
    assert not any("doubly linked" in n["a"]["text"] + n["b"]["text"] for n in ix.near)


def test_unknown_session_questions_are_excluded_from_repeat_counts():
    docs = [doc("a", "1ST YEAR/x/2022.pdf"), doc("b", "1ST YEAR/x/undated.pdf")]
    ix = _index(docs, [chunk("a", 1, ds_paper("Autumn 2022")),
                       chunk("b", 1, "Subject: Data Structure (Code: IT101025IT) " + Q_SPARSE + Q_HANOI)])
    assert ix.exact == []
    assert ix.stats["questions_excluded_unknown_session"] >= 1
    assert analysis.repeats(ix, {"subject": "Data Structures"})["coverage"]["questions_in_scope_with_unknown_session"] >= 1


def test_recurring_topics_count_distinct_papers_and_priorities_are_labelled():
    docs = [doc(f"d{i}", f"1ST YEAR/x/{i}.pdf") for i in range(4)]
    sessions = ["Autumn 2021", "Autumn 2022", "Autumn 2023", "Autumn 2024"]
    chunks = [chunk(f"d{i}", 1, header("Data Structure", s) + Q_LIST + (Q_HANOI if i == 0 else Q_QUEUE))
              for i, s in enumerate(sessions)]
    chunks.append(chunk("d0", 2, Q_LIST.replace("Q.2", "Q.7").replace("end", "beginning")))   # same paper twice
    ix = _index(docs, chunks)
    t = {r["topic"]: r for r in analysis.topics(ix, {"subject": "Data Structures"})["topics"]}
    assert t["Linked lists"]["papers"] == 4 and t["Linked lists"]["papers_total"] == 4
    assert t["Linked lists"]["coverage_pct"] == 100
    pr = analysis.priorities(ix, {"subject": "Data Structures"})
    labels = {r["topic"]: r["priority"] for r in pr["topics"]}
    assert labels["Linked lists"] == "High coverage"
    assert "not a prediction" in pr["note"]


def test_branch_and_semester_filters_are_real_filters():
    docs = [doc("it", "3RD YEAR/5TH SEMESTER/INFORMATION TECHNOLOGY/PYQS/CN.pdf"),
            doc("me", "3RD YEAR/5TH SEMESTER/MECHANICAL ENGINEERING/HMT.pdf")]
    ix = _index(docs, [
        chunk("it", 1, header("Computer Networks", "Nov 2022", code="IT105102IT", branch="Information Technology",
                              sem="Fifth") + "Q.1 Explain congestion control in TCP and compare it with flow control. [5] "),
        chunk("me", 1, header("Heat and Mass Transfer", "Nov 2022", code="ME105101ME", branch="Mechanical",
                              sem="Fifth") + "Q.1 Derive the general heat conduction equation in cartesian coordinates. [5] ")])
    it = analysis.papers(ix, {"branch": "IT", "semester": 5})
    assert [p["subject"] for p in it["papers"]] == ["Computer Networks"]
    assert analysis.papers(ix, {"branch": "IT", "semester": 7})["total_papers"] == 0


def test_missing_page_numbers_stay_missing():
    ix = _index([doc("x", "3RD YEAR/5TH SEMESTER/INFORMATION TECHNOLOGY/ESE CN.docx")],
                [chunk("x", None, header("Computer Networks", "Fall 2022", code="IT105102IT")
                       + "Q.1 Explain congestion control in TCP and compare it with flow control. [5] ")])
    cite = analysis.questions(ix, {"subject": "Computer Networks"})["questions"][0]
    assert cite["page"] is None and cite["file_name"] == "ESE CN.docx"
    assert ix.stats["papers_without_page_numbers"] == 1


def test_unapproved_documents_and_chunks_are_excluded():
    docs = [doc("ok", "1ST YEAR/x/ok.pdf"), doc("no", "1ST YEAR/x/secret.pdf", approved=False)]
    chunks = [chunk("ok", 1, ds_paper("Autumn 2022")), chunk("no", 1, ds_paper("Autumn 2023")),
              chunk("ok", 2, ds_paper("Autumn 2024"), approved=False)]
    ix = _index(docs, chunks)
    files = {s["file_name"] for p in ix.papers.values() for s in p.sources}
    assert files == {"ok.pdf"} and {p.term for p in ix.papers.values()} == {"Autumn 2022"}


def test_chunk_overlap_does_not_duplicate_questions():
    d = doc("f", "1ST YEAR/x/f.pdf")
    ix = _index([d], [chunk("f", 1, ds_paper("Autumn 2022"), 0), chunk("f", 1, Q_LIST + Q_STACK, 1)])
    texts = [q.text for p in ix.papers.values() for q in p.questions]
    assert len(texts) == len(set(texts)) == 4


def test_unreadable_documents_are_reported_and_merged_text_is_uncertain():
    merged = "Q.1 " + " ".join(["Explain the stack data structure and its applications in detail"] * 12)
    ix = _index([doc("u", "1ST YEAR/x/blank.pdf"), doc("m", "1ST YEAR/x/merged.pdf")],
                [chunk("u", 1, "Scanned with OKEN Scanner ~~ ||| ."), chunk("m", 1, header("Data Structure", "Autumn 2022") + merged)])
    assert {"file_name": "blank.pdf", "folder": "1ST YEAR/x"} in ix.docs_without_questions
    assert all(q.uncertain for p in ix.papers.values() for q in p.questions)


def test_absent_subject_gives_no_match_with_related_questions_labelled():
    ix = _index([doc("e", "3RD YEAR/5TH SEMESTER/ELECTRONICS AND COMMUNICATION ENGINEERING/OS.pdf")],
                [chunk("e", 2, header("Operating Systems", "Sep 2023", "Mid", "EC105302EC", "ECE", "Fifth")
                       + "Q.5 Explain a loosely coupled peer to peer architecture of the distributed system "
                         "with two applications. [5] ")])
    out = analysis.papers(ix, {"subject_query": "Sem 7 IT distributed systums pyqs", "branch": "IT", "semester": 7})
    assert out["total_papers"] == 0 and out["resolution"]["absent"] is True
    assert "No approved paper for Distributed Systems" in out["no_match_reason"]
    rel = out["related_questions"][0]
    assert rel["subject"] == "Operating Systems" and rel["page"] == 2 and rel["relation"].startswith("related")


def test_topic_example_shows_the_topic_in_its_visible_opening():
    late = ("Q.1 What is a circular linked list? Write pseudo code to insert a node at the start and show the "
            "resulting list after three insertions and two deletions from the front of the queue. [5] ")
    early = "Q.2 Explain how a circular queue overcomes the limitation of a linear queue array. [5] "
    ix = _index([doc("a", "1ST YEAR/x/a.pdf")], [chunk("a", 1, header("Data Structure", "Autumn 2022") + late + early)])
    paper = next(iter(ix.papers.values()))
    assert paper.topics["Queues (circular / priority / deque)"].text.startswith("Explain how a circular queue")


def test_exam_instruction_tables_are_not_questions():
    units = split_questions("All parts of each question are to be attempted at one place. | S | Questions | Course | "
                            "Blooms | No. | Outcome Q.1 Explain bubble sort and trace it on the list 77 33 44 11 88. [5] ")
    assert [u["text"][:19] for u in units] == ["Explain bubble sort"]


def test_related_questions_skip_ocr_fragments_and_duplicates():
    good = "Q.5 Explain a loosely coupled peer to peer architecture of the distributed system with applications. [5] "
    merged = "Q.6 " + " ".join(["Explain the drivers of smart grid and the role of a distributed system"] * 8) + " [5] "
    docs = [doc("e", "3RD YEAR/5TH SEMESTER/ELECTRONICS AND COMMUNICATION ENGINEERING/a.pdf"),
            doc("f", "3RD YEAR/5TH SEMESTER/ELECTRONICS AND COMMUNICATION ENGINEERING/copy.pdf")]
    ix = _index(docs, [chunk("e", 2, header("Operating Systems", "Sep 2023", "Mid", "EC105302EC", "ECE", "Fifth") + good + merged),
                       chunk("f", 4, header("Operating Systems", "Sep 2023", "Mid", "EC105399EC", "ECE", "Fifth") + good)])
    rel = analysis.papers(ix, {"subject_query": "distributed systems"})["related_questions"]
    assert len(rel) == 1 and rel[0]["text"].startswith("Explain a loosely coupled")


def test_repeat_answer_states_teacher_limitation_and_coverage():
    ix = _index([doc("a", "1ST YEAR/x/a.pdf")], [chunk("a", 1, ds_paper("Autumn 2022"))])
    out = analysis.repeats(ix, {})
    assert out["teacher_attribution"]["available"] is False
    assert "cannot establish whether a particular teacher repeats questions" in out["teacher_attribution"]["statement"]
    assert out["summary"]["conclusion"].startswith("Not enough papers")
    assert out["coverage"]["complete_corpus_scan"] is True


def test_compare_lists_sessions_and_discloses_unknown_ones():
    docs = [doc("a", "1ST YEAR/x/a.pdf"), doc("b", "1ST YEAR/x/b.pdf"), doc("c", "1ST YEAR/x/c.pdf")]
    ix = _index(docs, [chunk("a", 1, ds_paper("Autumn 2022")), chunk("b", 1, ds_paper("Spring 2023", "Mid") + Q_HANOI),
                       chunk("c", 1, "Subject: Data Structure (Code: IT101025IT) " + Q_QUEUE + FILLER)])
    out = analysis.compare(ix, {"subject": "Data Structures"})
    assert [r["session"] for r in out["sessions"]] == ["Autumn 2022", "Spring 2023"]
    assert out["papers_with_unknown_session"] == 1


def test_large_corpus_builds_quickly_and_results_are_bounded():
    docs, chunks = [], []
    for i in range(300):
        fid = f"f{i}"
        docs.append(doc(fid, f"1ST YEAR/bulk/{i}.pdf"))
        year = 2010 + i % 15
        qs = "".join(f"Q.{k} Explain concept number {i}-{k} of the bulk subject with a worked example. [5] "
                     for k in range(1, 9))
        chunks.append(chunk(fid, 1, header("Data Structure", f"Nov {year}", code=f"IT10{i:04d}IT") + qs + Q_SPARSE))
    started = time.time()
    ix = _index(docs, chunks)
    assert time.time() - started < 30
    out = analysis.repeats(ix, {"subject": "Data Structures"}, limit=500)
    assert len(out["exact"]) <= 50 and out["summary"]["exact_repeats"] >= 1


# ---- cache ------------------------------------------------------------------------------------------
def test_cache_rebuilds_on_fingerprint_change_and_invalidate():
    state = {"fp": "v1", "loads": 0}

    def loader(_db):
        state["loads"] += 1
        return [doc("a", "1ST YEAR/x/a.pdf")], [chunk("a", 1, ds_paper("Autumn 2022"))]

    c = AnalyticsCache(check_interval_s=0, loader=loader, fingerprinter=lambda _db: state["fp"])
    first = c.get(None)
    assert c.get(None) is first and state["loads"] == 1          # unchanged fingerprint: reused
    state["fp"] = "v2"
    assert c.get(None) is not first and state["loads"] == 2       # new approval/update: rebuilt
    c.invalidate()
    c.get(None)
    assert state["loads"] == 3


def test_cache_respects_check_interval():
    calls = {"fp": 0}

    def fp(_db):
        calls["fp"] += 1
        return "same"

    c = AnalyticsCache(check_interval_s=3600, loader=lambda _db: ([], []), fingerprinter=fp)
    c.get(None)
    c.get(None)
    assert calls["fp"] == 1


def test_concurrent_first_requests_build_once():
    started = threading.Event()

    def slow_loader(_db):
        started.set()
        time.sleep(0.3)
        return [doc("a", "1ST YEAR/x/a.pdf")], [chunk("a", 1, ds_paper("Autumn 2022"))]

    c = AnalyticsCache(check_interval_s=3600, loader=slow_loader, fingerprinter=lambda _db: "fp")
    results = []
    threads = [threading.Thread(target=lambda: results.append(c.get(None))) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert c.builds == 1 and len({id(r) for r in results}) == 1


# ---- endpoints ----------------------------------------------------------------------------------------
@pytest.fixture
def client():
    from app.api import analytics_routes
    ix = _index([doc("a", "1ST YEAR/x/2022.pdf"), doc("b", "1ST YEAR/x/2023.pdf")],
                [chunk("a", 3, ds_paper("Autumn 2022")), chunk("b", 7, header("Data Structure", "Autumn 2023")
                                                                + Q_SPARSE + Q_HANOI + Q_QUEUE)])
    app = FastAPI()
    app.include_router(analytics_routes.router)
    app.dependency_overrides[analytics_routes.get_index] = lambda: ix
    return TestClient(app)


def test_endpoints_require_the_service_secret(client):
    assert client.post("/analytics/repeats", json={}).status_code == 401
    assert client.post("/analytics/repeats", json={}, headers={"X-RAG-Secret": "wrong"}).status_code == 401


def test_repeats_endpoint_returns_structured_evidence(client):
    r = client.post("/analytics/repeats", json={"subject_query": "data structures"}, headers={"X-RAG-Secret": SECRET})
    body = r.json()
    assert r.status_code == 200 and body["summary"]["exact_repeats"] == 1
    assert body["exact"][0]["citations"][0]["file_name"] in {"2022.pdf", "2023.pdf"}
    assert body["teacher_attribution"]["available"] is False


def test_endpoint_validation_and_pagination(client):
    h = {"X-RAG-Secret": SECRET}
    assert client.post("/analytics/papers", json={"limit": 500}, headers=h).status_code == 422
    assert client.post("/analytics/papers", json={"semester": 11}, headers=h).status_code == 422
    assert client.post("/analytics/papers", json={"branch": "XYZ"}, headers=h).status_code == 422
    first = client.post("/analytics/papers", json={"limit": 1}, headers=h).json()
    second = client.post("/analytics/papers", json={"limit": 1, "offset": 1}, headers=h).json()
    assert first["total_papers"] == 2 and first["papers"][0]["paper_id"] != second["papers"][0]["paper_id"]


def test_endpoint_returns_503_without_details_when_index_fails():
    from app.api import analytics_routes
    from pymongo.errors import ServerSelectionTimeoutError

    class Broken:
        def get(self, _db):
            raise ServerSelectionTimeoutError("No servers found for the mongodb cluster (internal detail)")

    app = FastAPI()
    app.include_router(analytics_routes.router)
    app.dependency_overrides[analytics_routes.get_database] = lambda: None
    original = analytics_routes.cache
    analytics_routes.cache = Broken()
    try:
        r = TestClient(app).post("/analytics/overview", json={}, headers={"X-RAG-Secret": SECRET})
    finally:
        analytics_routes.cache = original
    assert r.status_code == 503 and "mongodb" not in r.text.lower()


# ---- portal-facing fixes in the existing retrieval path ------------------------------------------------
def test_branch_IT_is_not_a_follow_up_pronoun():
    from app.rag.query_rewriter import rewrite_query
    history = ["NIT Raipur data structure pyqs", "any other subject pyqs?"]
    assert "any other" not in rewrite_query("Sem 7 IT distributed systems pyqs for the end semester exam", history)
    assert rewrite_query("what about it", ["Data structures pyqs"]).startswith("Data structures pyqs")


def test_any_other_is_filler_in_keyword_queries():
    from app.retrieval.keyword_search import keyword_query
    assert keyword_query("any other subject pyqs") == "any other subject pyqs"     # nothing left -> original
    assert keyword_query("any other strata control questions") == "strata control"
