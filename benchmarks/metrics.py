"""Retrieval metrics (binary relevance). Pure functions, unit-tested in tests/test_benchmark_metrics.py."""
import math
import re
from typing import Hashable, Sequence

_WORD = re.compile(r"[a-z0-9]+")


def capped_recall(ranked: Sequence[Hashable], relevant: set, k: int) -> float | None:
    """Distinct relevant items in the top k / min(k, |relevant|). None when nothing is relevant."""
    if not relevant:
        return None
    found = {x for x in ranked[:k] if x in relevant}
    return len(found) / min(k, len(relevant))


def precision(ranked: Sequence[Hashable], relevant: set, k: int) -> float | None:
    top = list(ranked[:k])
    if not top or not relevant:
        return None if not relevant else 0.0
    return sum(1 for x in top if x in relevant) / len(top)


def reciprocal_rank(ranked: Sequence[Hashable], relevant: set) -> float | None:
    if not relevant:
        return None
    for i, x in enumerate(ranked, start=1):
        if x in relevant:
            return 1.0 / i
    return 0.0


def ndcg(ranked: Sequence[Hashable], relevant: set, k: int) -> float | None:
    """Binary nDCG@k; a relevant item counts once (repeats of the same page add no gain)."""
    if not relevant:
        return None
    seen, dcg = set(), 0.0
    for i, x in enumerate(ranked[:k], start=1):
        if x in relevant and x not in seen:
            seen.add(x)
            dcg += 1.0 / math.log2(i + 1)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal


def shingles(text: str, n: int = 3) -> set:
    words = _WORD.findall(text.casefold())
    if len(words) < n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def duplicate_rate(texts: Sequence[str], threshold: float = 0.5) -> float | None:
    """Share of results (after the first) that near-duplicate an earlier result."""
    if len(texts) < 2:
        return None if not texts else 0.0
    sh = [shingles(t) for t in texts]
    dups = sum(1 for i in range(1, len(sh)) if any(jaccard(sh[i], sh[j]) >= threshold for j in range(i)))
    return dups / (len(texts) - 1)


def mean(values) -> float | None:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None
