"""Query-time passage focusing, near-duplicate similarity, query intent and keyword term variants."""
import pytest

from app.rag.intent import PER_DOC_BREADTH, PER_DOC_DEPTH, detect_intent, per_doc_limit
from app.retrieval.keyword_search import keyword_query, phrase_span, term_groups, term_variants
from app.retrieval.passages import ELLIPSIS, focus, fold, jaccard, query_terms, shingles


# --- passages.focus --------------------------------------------------------------------------------------
def _long_page() -> str:
    filler = [f"Q{i}. Explain topic number {i} with a suitable diagram and an example." for i in range(1, 30)]
    filler.insert(20, "Q99. Explain deadlock avoidance using the banker's algorithm.")
    return "\n".join(filler)


def test_focus_returns_short_text_unchanged():
    text = "Q1. Define a process."
    assert focus(text, ["process"], 500) == (text, None)


def test_focus_picks_matching_block_and_stays_within_budget():
    text = _long_page()
    passage, info = focus(text, query_terms("banker's algorithm deadlock"), 400)
    assert "Q99. Explain deadlock avoidance using the banker's algorithm." in passage
    assert len(passage) <= 400
    assert info["excerpt"] is True and info["of_chars"] == len(text) and info["matched_terms"] >= 2
    assert passage.startswith(ELLIPSIS) and passage.endswith(ELLIPSIS)


def test_focus_excerpt_is_verbatim():
    text = _long_page()
    passage, _ = focus(text, ["deadlock"], 400)
    for line in passage.split("\n"):
        if line != ELLIPSIS:
            assert line in text


def test_focus_without_matches_starts_at_the_beginning():
    text = _long_page()
    passage, info = focus(text, ["zebra"], 300)
    assert passage.startswith("Q1. ") and info["matched_terms"] == 0


def test_fold_handles_plurals():
    assert fold("queries") == "query" and fold("lists") == "list" and fold("boxes") == "box"
    assert fold("physics") == "physics" and fold("bus") == "bus"


def test_shingle_jaccard_detects_copies():
    a = shingles("Explain the working of a two pass assembler with a neat diagram.")
    b = shingles("Explain the working of a two pass assembler with a neat diagram")
    c = shingles("Define normalization and explain third normal form in databases.")
    assert jaccard(a, b) == 1.0
    assert jaccard(a, c) == 0.0
    assert jaccard(frozenset(), a) == 0.0


# --- intent ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("query,intent", [
    ("compare the 2023 and 2024 DBMS papers", "paper_comparison"),
    ("which questions are repeated in OS exams", "repeated_questions"),
    ("generate practice questions on graphs", "practice_questions"),
    ("pyqs of data structures", "pyq_search"),
    ("questions on normalization", "pyq_search"),
    ("summary of unit 3 computer networks", "summary"),
    ("Explain the working of a two pass assembler with a neat diagram", "exact_question"),
    ("what is paging", "explanation"),
])
def test_detect_intent(query, intent):
    assert detect_intent(query) == intent


def test_breadth_intents_limit_chunks_per_document():
    assert per_doc_limit("repeated_questions") == PER_DOC_BREADTH
    assert per_doc_limit("pyq_search") == PER_DOC_BREADTH
    assert per_doc_limit("explanation") == PER_DOC_DEPTH


# --- keyword term variants -------------------------------------------------------------------------------
@pytest.mark.parametrize("term,expected", [
    ("queue", ["queue", "queues"]),
    ("queries", ["queries", "query"]),
    ("trees", ["trees", "tree"]),
    ("physics", ["physics"]),
    ("data", ["data"]),
    ("its", ["its"]),
    ("linked", ["linked"]),
    ("from", ["from"]),
    ("quickly", ["quickly"]),
    ("2025", ["2025"]),
])
def test_term_variants(term, expected):
    assert term_variants(term) == expected


def test_term_groups_drop_filler_and_keep_one_group_per_term():
    # keyword_search() passes the filler-free query (keyword_query) to term_groups()
    groups = term_groups(keyword_query("please explain stack and queues"))
    assert groups == [["stack", "stacks"], ["queues", "queue"]]


def test_phrase_span_keeps_original_wording_between_content_words():
    assert phrase_span("explain stack and queue") == "stack and queue"
