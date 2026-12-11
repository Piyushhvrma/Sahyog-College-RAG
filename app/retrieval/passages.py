"""Query-time passage shaping for retrieved chunks.

The portal sends at most 1,800 characters of each passage to the LLM. Most stored chunks were cut at ~3,200
characters (800 tokens), so a matching question in the second half of a page never reached the model. A chunk
longer than `max_chars` is therefore returned as its most query-relevant excerpt: whole blocks (a question
with its sub-parts, a table, a paragraph) around the best-matching block, grown with neighbouring blocks up to
the budget. The excerpt is verbatim, so the chunk id and page citation stay correct; elided text is marked
with an ellipsis line.

Near-duplicate detection (copies of the same paper page in several compilations) uses word-trigram Jaccard
similarity of the full chunk text.
"""
import re
from typing import Optional

from app.ingestion.structure import page_blocks, question_numbers

_WORD = re.compile(r"[a-z0-9]+")
ELLIPSIS = "…"


def fold(word: str) -> str:
    """Minimal English plural folding for matching ("lists" -> "list", "queries" -> "query")."""
    w = word.casefold()
    if len(w) <= 3 or not w.isalpha():
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if re.search(r"(?:ch|sh|x|z|ss)es$", w):
        return w[:-2]
    if w.endswith("s") and not re.search(r"(?:ss|us|is|ics)$", w):
        return w[:-1]
    return w


def tokens(text: str) -> list[str]:
    return [fold(w) for w in _WORD.findall(text.casefold())]


def query_terms(query: str) -> list[str]:
    """Distinct content terms of the query (conversational and corpus-generic words removed)."""
    from app.retrieval.keyword_search import keyword_query
    return list(dict.fromkeys(t for t in tokens(keyword_query(query)) if len(t) > 1))


def _score(unit_tokens: list[str], terms: list[str]) -> float:
    if not terms or not unit_tokens:
        return 0.0
    present = set(unit_tokens)
    score = float(sum(1 for t in terms if t in present))
    if score:
        bigrams = set(zip(unit_tokens, unit_tokens[1:]))
        score += 0.5 * sum(1 for pair in zip(terms, terms[1:]) if pair in bigrams)
    return score


def _units(text: str, max_chars: int) -> list[str]:
    """Blocks of the chunk; a block that alone exceeds the budget is replaced by its lines, and a single
    line that does is replaced by its sentences."""
    out: list[str] = []
    for block in page_blocks(text):
        if block.chars <= max_chars:
            out.append(block.text)
            continue
        for line in block.lines:
            if len(line) <= max_chars:
                out.append(line)
            else:
                out.extend(s for s in re.split(r"(?<=[.!?;])\s+", line) if s)
    return out


def focus(text: str, terms: list[str], max_chars: int) -> tuple[str, Optional[dict]]:
    """(passage, excerpt_info). Text within budget is returned unchanged with info None."""
    if len(text) <= max_chars:
        return text, None
    units = _units(text, max_chars)
    if not units:
        return text[:max_chars], {"excerpt": True, "of_chars": len(text)}
    scores = [_score(tokens(u), terms) for u in units]
    best = max(range(len(units)), key=lambda i: (scores[i], -i))
    if scores[best] == 0:
        best = 0
    budget = max_chars - 4                  # room for leading/trailing ellipsis lines
    first = last = best
    size = len(units[best])
    if size > budget:                       # one oversized sentence: hard cut, still verbatim
        units[best] = units[best][:budget]
        size = budget
    while True:
        options = []
        if last + 1 < len(units) and size + 1 + len(units[last + 1]) <= budget:
            options.append((scores[last + 1], 1, last + 1))
        if first > 0 and size + 1 + len(units[first - 1]) <= budget:
            options.append((scores[first - 1], 0, first - 1))
        if not options:
            break
        _, forward, idx = max(options)      # higher score first; on a tie, continue forwards
        size += 1 + len(units[idx])
        if forward:
            last = idx
        else:
            first = idx
    parts = ([ELLIPSIS] if first > 0 else []) + units[first:last + 1] + (
        [ELLIPSIS] if last + 1 < len(units) else [])
    passage = "\n".join(parts)
    return passage, {"excerpt": True, "of_chars": len(text), "matched_terms": int(scores[best])}


def passage_question_numbers(text: str) -> list[str]:
    return question_numbers(page_blocks(text))


# --- near duplicates ------------------------------------------------------------------------------------
def shingles(text: str, n: int = 3) -> frozenset:
    words = _WORD.findall(text.casefold())
    if len(words) < n:
        return frozenset([" ".join(words)]) if words else frozenset()
    return frozenset(" ".join(words[i:i + n]) for i in range(len(words) - n + 1))


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)
