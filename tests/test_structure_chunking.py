"""Structure-aware chunking (CHUNKER_VERSION 2): question atomicity, sub-part splitting with the stem,
table header repetition, verbatim text and page boundaries."""
from app.ingestion.chunker import CHUNKER_VERSION, chunk_page, chunk_pages, estimate_tokens
from app.ingestion.loader import Page
from app.ingestion.structure import is_table_row, page_blocks, question_numbers

PAPER = """SAHYOG INSTITUTE OF TECHNOLOGY
Mid Semester Examination Dec 2025
Subject: Data Structures (CS301)
Q1. Explain the difference between a stack and a queue.
(a) Give two applications of a stack.
(b) Write the algorithm for enqueue.
Q2. Define a binary search tree.
Insert 50, 30, 70, 20 and draw the final tree.
Q3. What is hashing? Explain linear probing."""


def _words(text: str) -> list[str]:
    return text.split()


def test_page_blocks_finds_header_and_questions_with_subparts():
    blocks = page_blocks(PAPER)
    header = next(b for b in blocks if b.kind == "header")
    assert header.lines == ["Mid Semester Examination Dec 2025", "Subject: Data Structures (CS301)"]
    assert question_numbers(blocks) == ["Q1", "Q2", "Q3"]
    q1 = next(b for b in blocks if b.number == "Q1")
    assert len(q1.lines) == 3 and q1.subparts == [1, 2]
    q2 = next(b for b in blocks if b.number == "Q2")
    assert "Insert 50, 30, 70, 20" in q2.text      # continuation line stays with its question


def test_page_blocks_preserves_every_line_in_order():
    blocks = page_blocks(PAPER)
    assert [ln for b in blocks for ln in b.lines] == [ln.strip() for ln in PAPER.split("\n") if ln.strip()]


def test_bare_numbers_are_questions_only_without_q_markers():
    plain = "1. Explain recursion with an example.\n2. Define a pointer."
    assert question_numbers(page_blocks(plain)) == ["Q1", "Q2"]
    mixed = "Q1. Answer any two.\n1. Explain recursion with an example.\n2. Define a pointer."
    assert question_numbers(page_blocks(mixed)) == ["Q1"]        # 1./2. are parts of Q1 here


def test_table_needs_two_rows_and_ocr_subpart_grid_is_not_a_table():
    assert is_table_row("Name | Roll | Marks")
    assert not is_table_row("(A) _| What is a stack? | 8")
    single = page_blocks("Intro text\nA | B | C\nMore text")
    assert "table" not in [b.kind for b in single]
    table = page_blocks("Intro text\nA | B | C\n1 | 2 | 3\n4 | 5 | 6")
    assert [b.kind for b in table] == ["text", "table"]


def test_question_is_never_split_across_chunks_when_it_fits():
    ch = chunk_page(Page(PAPER, page_number=4), target_tokens=60, overlap_tokens=10, max_tokens=200)
    for number in ("Q1", "Q2", "Q3"):
        holding = [c for c in ch if number in c.question_numbers]
        assert len(holding) == 1, number
    q1_chunk = next(c for c in ch if "Q1" in c.question_numbers)
    assert "(b) Write the algorithm for enqueue." in q1_chunk.text
    assert all(c.page_number == 4 for c in ch)
    assert "question" in q1_chunk.block_kinds


def test_chunk_text_is_verbatim_from_the_page():
    ch = chunk_page(Page(PAPER, page_number=1), target_tokens=60, overlap_tokens=10, max_tokens=200)
    page_words = _words(PAPER)
    for c in ch:
        cw = _words(c.text)
        assert any(page_words[i:i + len(cw)] == cw for i in range(len(page_words) - len(cw) + 1))


def test_oversized_question_splits_at_subparts_and_repeats_short_stem():
    parts = "\n".join(f"({chr(97 + i)}) " + "Explain the working of this component in detail. " * 6
                      for i in range(6))
    text = "Q5. Answer the following about compilers.\n" + parts
    ch = chunk_page(Page(text, page_number=2), target_tokens=150, overlap_tokens=20, max_tokens=200)
    assert len(ch) > 1
    assert all(c.question_numbers == ["Q5"] for c in ch)
    assert all(c.text.startswith("Q5. Answer the following about compilers.") for c in ch)
    assert all(estimate_tokens(c.text) <= 200 for c in ch)
    # every sub-part appears, none is cut in half
    for i in range(6):
        marker = f"({chr(97 + i)}) "
        assert sum(c.text.count(marker) for c in ch) == 1


def test_large_table_split_by_rows_repeats_header():
    header = "Process | Arrival | Burst | Priority"
    rows = [f"P{i} | {i} | {i + 3} | {i % 4}" for i in range(80)]
    ch = chunk_page(Page("\n".join([header] + rows), page_number=9), target_tokens=120, overlap_tokens=20,
                    max_tokens=150)
    assert len(ch) > 1
    assert all(c.text.split("\n")[0] == header for c in ch)
    assert all("table" in c.block_kinds for c in ch)
    body = [ln for c in ch for ln in c.text.split("\n")[1:]]
    assert body == rows                                   # every row exactly once, in order


def test_max_tokens_caps_prose_chunks():
    prose = " ".join(f"Sentence {i} describes memory management and paging in detail." for i in range(300))
    ch = chunk_page(Page(prose, page_number=1), target_tokens=300, overlap_tokens=40, max_tokens=320)
    assert len(ch) > 1
    assert all(estimate_tokens(c.text) <= 320 for c in ch)


def test_ocr_flag_and_version_carried_to_chunks():
    ch = chunk_pages([Page("Q1. Define entropy.", page_number=1, ocr=True),
                      Page("Q2. Define enthalpy.", page_number=2)])
    assert [c.ocr for c in ch] == [True, False]
    assert CHUNKER_VERSION == 2
