"""Structure-aware, page-aware chunker.

Each page is split into logical blocks (app.ingestion.structure): exam header, numbered questions with their
sub-parts, headings, tables and prose. Blocks are packed into chunks of about `target_tokens`:

* A question block (stem, sub-parts and any data table inside it) is kept whole up to `max_tokens`, so Q1(a),
  Q1(b) and Q1(c) never become unrelated fragments. A larger question is split at its sub-parts and every piece
  repeats the question stem; only a single oversized sub-part falls back to line and sentence splits.
* A table is kept whole up to `max_tokens`; a larger table is split by rows and every piece repeats the
  header row, so cells keep their column names.
* Prose is packed line by line with `overlap_tokens` of trailing lines carried into the next chunk; a single
  long line is split at sentence boundaries, and hard-wrapped only when one sentence is itself too long.
* A small leading fragment (for example an exam header) is merged with the next block instead of becoming a
  chunk of its own.

Chunks never cross page/slide boundaries, so every chunk keeps a trustworthy page number, and text is never
rewritten (a question stem repeated in a split piece is the page's own text). Token counts are estimated as
~4 characters per token, which avoids a tokenizer download and is accurate enough for sizing. The effective cap
is max(max_tokens, target_tokens): with target 400 and max 425 every chunk stays below the portal's
1,800-character passage limit; with the older target of 800 chunks keep their previous size.
"""
import re
from dataclasses import dataclass, field
from typing import Optional

from app.ingestion.loader import Page
from app.ingestion.structure import Block, page_blocks

CHARS_PER_TOKEN = 4
CHUNKER_VERSION = 2
_SENTENCE = re.compile(r"(?<=[.!?;])\s+")
MIN_CHUNK_SHARE = 0.35          # a chunk smaller than 35% of the target absorbs the next block if it fits
MAX_STEM_SHARE = 0.4            # a stem longer than this share of the maximum is not repeated


def estimate_tokens(text: str) -> int:
    return max(1, (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN) if text else 0


@dataclass
class Chunk:
    text: str
    page_number: Optional[int]
    heading: Optional[str]
    label: str
    chunk_index: int = 0
    question_numbers: list[str] = field(default_factory=list)
    block_kinds: list[str] = field(default_factory=list)
    ocr: bool = False


@dataclass
class _Unit:
    lines: list[str]
    kind: str
    number: Optional[str]
    heading: Optional[str]

    @property
    def chars(self) -> int:
        return len("\n".join(self.lines))


def _split_line(line: str, max_chars: int) -> list[str]:
    """Split an oversized line by sentence, then hard-wrap a sentence that is itself too long."""
    if len(line) <= max_chars:
        return [line]
    out: list[str] = []
    cur = ""
    for sent in _SENTENCE.split(line):
        if len(sent) > max_chars:
            if cur:
                out.append(cur)
                cur = ""
            out.extend(sent[i:i + max_chars] for i in range(0, len(sent), max_chars))
            continue
        if cur and len(cur) + 1 + len(sent) > max_chars:
            out.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        out.append(cur)
    return out


def _pack_lines(lines: list[str], max_chars: int, prefix: list[str] | None = None) -> list[list[str]]:
    """Group lines into pieces of at most max_chars (each piece starting with `prefix`)."""
    prefix = prefix or []
    budget = max(1, max_chars - len("\n".join(prefix)) - (1 if prefix else 0))
    pieces: list[list[str]] = []
    cur: list[str] = []
    size = 0
    for line in lines:
        for part in _split_line(line, budget):
            add = len(part) + (1 if cur else 0)
            if cur and size + add > budget:
                pieces.append(prefix + cur)
                cur, size = [], 0
                add = len(part)
            cur.append(part)
            size += add
    if cur:
        pieces.append(prefix + cur)
    return pieces


def _split_block(b: Block, max_chars: int) -> list[list[str]]:
    if b.chars <= max_chars:
        return [b.lines]
    if b.kind == "question" and b.subparts:
        stem = b.lines[: b.subparts[0]]
        stem_chars = len("\n".join(stem))
        repeat = stem if stem_chars <= max_chars * MAX_STEM_SHARE else []
        bounds = b.subparts + [len(b.lines)]
        groups = [b.lines[s:e] for s, e in zip(bounds, bounds[1:])]
        pieces: list[list[str]] = []
        cur: list[str] = [] if repeat else list(stem)
        if not repeat and len("\n".join(cur)) > max_chars:
            pieces.extend(_pack_lines(cur, max_chars))
            cur = []
        for group in groups:
            candidate = cur + group
            if len("\n".join(repeat + candidate)) <= max_chars:
                cur = candidate
                continue
            if cur:
                pieces.append(repeat + cur)
            if len("\n".join(repeat + group)) <= max_chars:
                cur = list(group)
            else:
                pieces.extend(_pack_lines(group, max_chars, prefix=repeat))
                cur = []
        if cur:
            pieces.append(repeat + cur)
        return pieces
    if b.kind == "table" and len(b.lines) > 1 and len(b.lines[0]) <= max_chars * MAX_STEM_SHARE:
        return _pack_lines(b.lines[1:], max_chars, prefix=[b.lines[0]])
    return _pack_lines(b.lines, max_chars)


def _units(page: Page, target_chars: int, max_chars: int) -> list[_Unit]:
    units: list[_Unit] = []
    heading: Optional[str] = None
    for b in page_blocks(page.text):
        if b.kind == "heading":
            heading = b.lines[0].lstrip("# ").strip()
        if b.kind in ("text", "heading"):
            # Prose packs line by line, so it can be split anywhere between lines (with overlap).
            for line in b.lines:
                for part in _split_line(line, target_chars):
                    units.append(_Unit([part], "text", None, heading))
            continue
        for piece in _split_block(b, max_chars):
            units.append(_Unit(piece, b.kind, b.number, heading))
    return units


def chunk_page(page: Page, target_tokens: int = 800, overlap_tokens: int = 100,
               max_tokens: int | None = None) -> list[Chunk]:
    if overlap_tokens >= target_tokens:
        raise ValueError("overlap must be smaller than target")
    target_chars = target_tokens * CHARS_PER_TOKEN
    max_chars = max(max_tokens or 0, target_tokens) * CHARS_PER_TOKEN
    overlap_chars = overlap_tokens * CHARS_PER_TOKEN
    min_chars = int(target_chars * MIN_CHUNK_SHARE)

    chunks: list[Chunk] = []
    cur: list[_Unit] = []
    carried = 0                     # leading units of `cur` that repeat the previous chunk (overlap)

    def size(units: list[_Unit]) -> int:
        return len("\n".join(ln for u in units for ln in u.lines))

    def flush() -> None:
        if len(cur) <= carried:
            return
        text = "\n".join(ln for u in cur for ln in u.lines).strip()
        if not text:
            return
        chunks.append(Chunk(
            text=text, page_number=page.page_number, heading=cur[0].heading, label=page.label,
            question_numbers=list(dict.fromkeys(u.number for u in cur if u.number)),
            block_kinds=sorted({u.kind for u in cur}), ocr=page.ocr))

    for unit in _units(page, target_chars, max_chars):
        current = size(cur)
        if cur and len(cur) > carried and current + 1 + unit.chars > target_chars:
            if current < min_chars and current + 1 + unit.chars <= max_chars:
                cur.append(unit)            # absorb: no tiny leading fragment
                continue
            flush()
            tail: list[_Unit] = []
            if cur[-1].kind == "text" and unit.kind == "text":
                tail_chars = 0
                for u in reversed(cur):
                    if u.kind != "text" or tail_chars + u.chars > overlap_chars:
                        break
                    tail.insert(0, u)
                    tail_chars += u.chars + 1
            cur, carried = tail, len(tail)
        cur.append(unit)
    flush()

    # A small trailing chunk joins the previous one when both fit within the maximum.
    if len(chunks) >= 2 and len(chunks[-1].text) < min_chars:
        prev, last = chunks[-2], chunks[-1]
        if last.text not in prev.text and len(prev.text) + 1 + len(last.text) <= max_chars:
            prev_lines = prev.text.split("\n")
            last_lines = last.text.split("\n")
            k = min(len(prev_lines), len(last_lines))
            while k and prev_lines[-k:] != last_lines[:k]:
                k -= 1
            prev.text = "\n".join(prev_lines + last_lines[k:])
            prev.question_numbers = list(dict.fromkeys(prev.question_numbers + last.question_numbers))
            prev.block_kinds = sorted(set(prev.block_kinds) | set(last.block_kinds))
            chunks.pop()
    if len(chunks) >= 2 and chunks[-1].text in chunks[-2].text:
        chunks.pop()
    return chunks


def chunk_pages(pages: list[Page], target_tokens: int = 800, overlap_tokens: int = 100,
                max_tokens: int | None = None) -> list[Chunk]:
    out: list[Chunk] = []
    for p in pages:
        out.extend(chunk_page(p, target_tokens, overlap_tokens, max_tokens))
    for i, c in enumerate(out):
        c.chunk_index = i
    return out
