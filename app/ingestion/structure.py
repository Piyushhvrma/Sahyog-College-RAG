"""Logical blocks of one page of extracted text: exam header, numbered questions with their sub-parts,
headings, tables and paragraphs.

Text is never rewritten. Every block is a run of the page's own lines, so a chunk (ingestion) or a passage
(query time) built from blocks is a verbatim excerpt and keeps its page citation. Detection is deliberately
conservative: a line that is not clearly a question marker, table row or heading stays ordinary text.

Question numbering. A page that uses "Q"-style markers (Q1, Q.2, Que 3, Question No. 4) treats bare numbers
("1.", "2)") inside a question as sub-parts; a page without them treats bare numbers as questions. Lettered
and roman markers ((a), b), (iv)) are always sub-parts, so Q1(a), Q1(b) and Q1(c) stay in one block.
"""
import re
from dataclasses import dataclass, field
from typing import Optional

_LEAD = r"^\s*(?:[|_\-–—•*>]\s*)*"
Q_MARKER = re.compile(_LEAD + r"Q(?:ue(?:stion)?s?|n)?\s*\.?\s*(?:no\.?\s*)?[.\-:]?\s*(\d{1,2})(?!\d)(?![.,]\d)",
                      re.I)
NUM_MARKER = re.compile(_LEAD + r"(\d{1,2})\s*[.)]\s+(?=[A-Za-z(\[\"'“‘])")
SUB_MARKER = re.compile(_LEAD + r"(?:\(\s*(?:[a-hA-H]|[ivxIVX]{1,4})\s*\)|(?:[a-hA-H]|[ivx]{1,4})\s*\)|[a-h]\s*\.\s)")
TABLE_ROW = re.compile(r"\S\s*\|\s*\S.*\|")          # at least two cell separators
HEADER_HINT = re.compile(
    r"(?i)national\s+institute|examination|\bexam\b|semester|\bsubject\b|course\s*code|paper\s*code|"
    r"max(?:imum)?\.?\s*marks|full\s*marks|time\s*(?:allowed|:)|duration|\broll\b|\bbranch\b|\bb\.?\s?tech\b|"
    r"instructions?|attempt\s+(?:any|all)|answer\s+(?:any|all)|compulsory|\bsession\b|\bdate\b")


def is_heading(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 100:
        return False
    if s.startswith("#"):
        return True
    if re.match(r"^(unit|module|chapter|section|part)\s+[\divxlc]+\b", s, re.I):
        return True
    if re.match(r"^\d+(\.\d+)*[.)]?\s+[A-Z][^.!?]{2,}$", s):
        return True
    letters = [c for c in s if c.isalpha()]
    return len(letters) >= 4 and s.upper() == s and len(s.split()) <= 10


@dataclass
class Block:
    kind: str                                  # header | question | heading | table | text
    lines: list[str] = field(default_factory=list)
    number: Optional[str] = None               # "Q3" for a question block
    subparts: list[int] = field(default_factory=list)   # line indexes where a sub-part starts

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    @property
    def chars(self) -> int:
        return len(self.text)


def question_number(line: str, q_style: bool) -> Optional[str]:
    m = Q_MARKER.match(line)
    if m:
        return f"Q{int(m.group(1))}"
    if not q_style:
        m = NUM_MARKER.match(line)
        if m and 0 < int(m.group(1)) <= 30:
            return f"Q{int(m.group(1))}"
    return None


def is_table_row(line: str) -> bool:
    """A delimited row ("a | b | c"). OCR of question papers printed in a grid gives lines such as
    "(A) _| What is ...? | 8", which are sub-parts, not table rows."""
    return bool(TABLE_ROW.search(line)) and not SUB_MARKER.match(line)


def page_blocks(text: str) -> list[Block]:
    """Split one page's text into blocks (non-empty lines only; line order and content preserved)."""
    lines = [ln for ln in (raw.strip() for raw in text.split("\n")) if ln]
    q_style = any(Q_MARKER.match(ln) for ln in lines)
    rowlike = [is_table_row(ln) for ln in lines]
    # A table needs at least two consecutive delimited rows; a lone line with pipes is ordinary text.
    table_line = [r and ((i > 0 and rowlike[i - 1]) or (i + 1 < len(lines) and rowlike[i + 1]))
                  for i, r in enumerate(rowlike)]
    blocks: list[Block] = []
    current: Optional[Block] = None
    seen_question = False

    def start(kind: str, line: str, number: Optional[str] = None) -> Block:
        b = Block(kind=kind, lines=[line], number=number)
        blocks.append(b)
        return b

    for i, line in enumerate(lines):
        number = question_number(line, q_style)
        if number:
            current = start("question", line, number)
            seen_question = True
            continue
        if current is not None and current.kind == "question":
            # Everything up to the next question marker belongs to the question, including its sub-parts,
            # data tables and continuation lines.
            if SUB_MARKER.match(line) or (q_style and NUM_MARKER.match(line)):
                current.subparts.append(len(current.lines))
            current.lines.append(line)
            continue
        if table_line[i]:
            if current is not None and current.kind == "table":
                current.lines.append(line)
            else:
                current = start("table", line)
            continue
        if is_heading(line) and not (not seen_question and HEADER_HINT.search(line)):
            current = start("heading", line)
            continue
        kind = "header" if not seen_question and HEADER_HINT.search(line) else "text"
        if current is not None and current.kind in ("text", "header") and (
                current.kind == kind or current.kind == "header"):
            current.lines.append(line)
        else:
            current = start(kind, line)
    return blocks


def question_numbers(blocks: list[Block]) -> list[str]:
    return list(dict.fromkeys(b.number for b in blocks if b.kind == "question" and b.number))
