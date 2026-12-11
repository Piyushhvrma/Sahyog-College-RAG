"""Offline stand-ins for the two Atlas-only search stages, so the real retrieval code can be benchmarked on a
read-only corpus snapshot without Atlas Search, a vector index, or any database writes.

* `LexicalIndex` emulates the Atlas Search queries in app/retrieval/keyword_search.py (`_atlas_search` strict
  all-terms pass with phrase boosts, `_atlas_search_relaxed` two-thirds pass) using Lucene-style BM25
  (k1=1.2, b=0.75, per-field statistics, lucene.standard-like tokenisation, no stemming, no stop words).
  It is an approximation: `benchmarks/run.py --validate-atlas` measures its agreement with the live index.
* `VectorIndex` is exact (brute-force) cosine search over the stored 768-d embeddings with the same
  approved-only filter; Atlas HNSW with numCandidates = 15 x limit returns (almost) the same neighbours at this
  corpus size, so this is an upper bound for the approximate index.
"""
import math
import re
from collections import Counter, defaultdict
from typing import Any, Iterable

from app.retrieval.keyword_search import relaxed_minimum_match

FIELDS = ("text", "file_name", "document_name", "heading", "subject")
K1, B = 1.2, 0.75
# UAX#29-like: words and numbers keep inner '.', ',' and apostrophes ("73,000", "u.s.a"); hyphens split.
_TOKEN = re.compile(r"\w+(?:[.,'’]\w+)*", re.UNICODE)


def analyze(text: str | None) -> list[str]:
    return [t.casefold() for t in _TOKEN.findall(text or "")]


def _matches_filters(doc: dict, filters: dict[str, Any]) -> bool:
    return all(doc.get(k) == v for k, v in filters.items())


class LexicalIndex:
    def __init__(self, chunks: Iterable[dict]):
        self.docs: list[dict] = list(chunks)
        self.tokens: list[dict[str, list[str]]] = []
        self.tf: list[dict[str, Counter]] = []
        df: dict[str, Counter] = {f: Counter() for f in FIELDS}
        total_len = Counter()
        has_field = Counter()
        self.postings: dict[str, set[int]] = defaultdict(set)
        for i, d in enumerate(self.docs):
            toks = {f: analyze(d.get(f)) for f in FIELDS}
            self.tokens.append(toks)
            tfs = {f: Counter(t) for f, t in toks.items()}
            self.tf.append(tfs)
            for f, c in tfs.items():
                if toks[f]:
                    has_field[f] += 1
                    total_len[f] += len(toks[f])
                df[f].update(c.keys())
                for term in c:
                    self.postings[term].add(i)
        self.n = {f: max(1, has_field[f]) for f in FIELDS}
        self.avgdl = {f: (total_len[f] / has_field[f]) if has_field[f] else 1.0 for f in FIELDS}
        self.df = df

    # -- scoring -------------------------------------------------------------------------------------
    def _idf(self, field: str, term: str) -> float:
        n, d = self.n[field], self.df[field].get(term, 0)
        return math.log(1 + (n - d + 0.5) / (d + 0.5))

    def _bm25(self, field: str, i: int, tf: float, idf: float) -> float:
        dl = len(self.tokens[i][field]) or 1
        return idf * tf / (tf + K1 * (1 - B + B * dl / self.avgdl[field]))

    def _term_score(self, i: int, term: str) -> float:
        return sum(self._bm25(f, i, self.tf[i][f][term], self._idf(f, term))
                   for f in FIELDS if self.tf[i][f].get(term))

    def _phrase_count(self, i: int, field: str, terms: list[str]) -> int:
        toks, n = self.tokens[i][field], len(terms)
        if n == 0 or len(toks) < n:
            return 0
        return sum(1 for s in range(len(toks) - n + 1) if toks[s:s + n] == terms)

    def _phrase_score(self, i: int, field: str, terms: list[str]) -> float:
        freq = self._phrase_count(i, field, terms)
        if not freq:
            return 0.0
        idf = sum(self._idf(field, t) for t in terms)
        return self._bm25(field, i, freq, idf)

    # -- Atlas emulation ------------------------------------------------------------------------------
    def _groups(self, query: str, groups: list[list[str]] | None) -> list[list[str]]:
        if groups is not None:
            return [[t for v in g for t in analyze(v)] or [v.casefold() for v in g] for g in groups]
        return [[t] for t in dict.fromkeys(analyze(query))]

    def _group_score(self, i: int, group: list[str]) -> float:
        # a clause whose query is a list of variants is a disjunction: matching variants add up
        return sum(self._term_score(i, t) for t in dict.fromkeys(group))

    def strict(self, query: str, limit: int, filters: dict[str, Any],
               groups: list[list[str]] | None = None, phrase: str | None = None) -> list[dict]:
        gs = self._groups(query, groups)
        if not gs:
            return []
        candidates = set.intersection(*(set().union(*(self.postings.get(t, set()) for t in g)) for g in gs))
        phrase = analyze(phrase or query)
        scored = []
        for i in candidates:
            s = sum(self._group_score(i, g) for g in gs)
            for field, boost in (("file_name", 20), ("document_name", 16), ("text", 5), ("heading", 4)):
                s += boost * self._phrase_score(i, field, phrase)
            scored.append((s, i))
        return self._emit(scored, limit, filters)

    def relaxed(self, query: str, limit: int, filters: dict[str, Any], min_terms: int = 3,
                groups: list[list[str]] | None = None) -> list[dict]:
        gs = self._groups(query, groups)
        if len(gs) < min_terms:
            return []
        need = relaxed_minimum_match(len(gs))
        hits = Counter()
        for g in gs:
            for i in set().union(*(self.postings.get(t, set()) for t in g)):
                hits[i] += 1
        scored = [(sum(self._group_score(i, g) for g in gs), i) for i, c in hits.items() if c >= need]
        return self._emit(scored, limit, filters)

    def _emit(self, scored: list[tuple[float, int]], limit: int, filters: dict[str, Any]) -> list[dict]:
        scored.sort(key=lambda x: (-x[0], x[1]))
        out = []
        for s, i in scored[: limit * 3]:
            d = self.docs[i]
            if not _matches_filters(d, filters):
                continue
            out.append({**d, "_kscore": s})
            if len(out) >= limit:
                break
        return out


class VectorIndex:
    def __init__(self, chunks: Iterable[dict], vectors: dict[str, list[float]]):
        import numpy as np
        self.np = np
        self.docs = [c for c in chunks if c["_id"] in vectors]
        m = np.asarray([vectors[c["_id"]] for c in self.docs], dtype=np.float32)
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        self.matrix = m / np.where(norms == 0, 1, norms)

    def scores(self, query_vector: list[float], ids) -> dict:
        """Atlas-style (1 + cos) / 2 score of the given chunk ids (hybrid_search.stored_vector_scores)."""
        np = self.np
        q = np.asarray(query_vector, dtype=np.float32)
        q = q / (np.linalg.norm(q) or 1)
        pos = getattr(self, "_pos", None) or {c["_id"]: i for i, c in enumerate(self.docs)}
        self._pos = pos
        return {i: float((1 + self.matrix[pos[i]] @ q) / 2) for i in ids if i in pos}

    def search(self, query_vector: list[float], limit: int, filters: dict[str, Any]) -> list[dict]:
        np = self.np
        q = np.asarray(query_vector, dtype=np.float32)
        q = q / (np.linalg.norm(q) or 1)
        sims = self.matrix @ q
        out = []
        for i in np.argsort(-sims):
            d = self.docs[int(i)]
            if not _matches_filters(d, filters):
                continue
            # Atlas vectorSearchScore for cosine is (1 + cos) / 2
            out.append({**d, "_vscore": float((1 + sims[int(i)]) / 2)})
            if len(out) >= limit:
                break
        return out
