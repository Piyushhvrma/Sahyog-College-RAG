"""Reproducible retrieval benchmark over a read-only corpus snapshot.

    python -m benchmarks.run --snapshot DIR --label NAME [--src PATH] [--vector] [--rechunk]
                             [--allow-gemini] [--out FILE] [--set KEY=VALUE ...]
    python -m benchmarks.run --snapshot DIR --validate-atlas      # live, read-only Atlas comparison

The snapshot (documents.json + chunks.json with embeddings) comes from `python -m benchmarks.snapshot DIR`.
The real retrieval code (`app.retrieval.hybrid_search.hybrid_search`, from --src if given, so an exported
copy of an older commit can be measured) runs against an in-memory mongomock copy of the snapshot; only the
Atlas-only stages are replaced by benchmarks.offline_engines. The portal's passage selection is reproduced
exactly (top_k 5 or 10 by its regex, 1,800 characters per passage, 9,000 in total), so "delivered" metrics
describe what the LLM actually receives. No database writes; Gemini is called only with --allow-gemini, to
embed queries (and re-chunked passages with --rechunk --vector) that are not yet in the local cache.
"""
import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATASET = Path(__file__).with_name("retrieval_dataset.json")

# --- portal emulation (sahyog-club-portal/backend/services/ragClient.service.js) -----------------------
PORTAL_OVERVIEW = re.compile(
    r"\b(?:important|imp|topics?|syllabus|overview|summar(?:y|ise|ize)|revision|revise|units?|chapters?|"
    r"covered|kya\s+kya|pyqs?|questions?)\b", re.I)
PORTAL_MAX_CHUNK_CHARS, PORTAL_MAX_CONTEXT_CHARS = 1800, 9000


def portal_top_k(query: str) -> int:
    return 10 if PORTAL_OVERVIEW.search(query) else 5


def _portal_folder(result: dict) -> str | None:
    sp = (result.get("metadata") or {}).get("source_path")
    if not isinstance(sp, str) or "/" not in sp:
        return None
    segs = [s.strip() for s in sp.split("/")[:-1] if s.strip()]
    return " / ".join(segs[-4:])[:120] if segs else None


def portal_select(results: list[dict]) -> list[dict]:
    """selectContextResults(): truncate each passage to 1,800 chars, stop before exceeding 9,000."""
    out, size = [], 0
    for r in results:
        text = (r.get("text") or "").strip()
        if not text:
            continue
        name = (r.get("document_name") or "College document").strip()[:200]
        page = r.get("page_number") if isinstance(r.get("page_number"), int) and r["page_number"] > 0 else None
        text = text[:PORTAL_MAX_CHUNK_CHARS]
        folder = _portal_folder(r)
        block = f"[{len(out) + 1}] Source: {name}{f', page {page}' if page else ''}" \
                f"{f' (folder: {folder})' if folder else ''}\n{text}"
        sep = 10 if out else 0
        if size + sep + len(block) > PORTAL_MAX_CONTEXT_CHARS:
            break
        out.append({**r, "text": text, "truncated": len(r.get("text", "").strip()) > PORTAL_MAX_CHUNK_CHARS})
        size += sep + len(block)
    return out


# --- snapshot -----------------------------------------------------------------------------------------
def flat(text: str) -> str:
    return " ".join((text or "").split())


def page_key(c: dict):
    return (c.get("document_id") or c.get("file_id"), c.get("page_number"))


def load_snapshot(snap: Path):
    docs = json.loads((snap / "documents.json").read_text(encoding="utf-8"))
    chunks = json.loads((snap / "chunks.json").read_text(encoding="utf-8"))
    chunks = [c for c in chunks if c.get("approved")]
    vectors = {c["_id"]: c.pop("embedding") for c in chunks if c.get("embedding")}
    for c in chunks:
        c.pop("embedding", None)
    return docs, chunks, vectors


def reconstruct_pages(chunks: list[dict]) -> dict[str, list[tuple]]:
    """Per document: [(page_number, label, text)] with the chunker's line overlap removed, i.e. the cleaned
    page text the chunker received (blank lines excepted). Lets chunking be compared on identical extraction."""
    by_doc = defaultdict(lambda: defaultdict(list))
    for c in chunks:
        by_doc[c["file_id"]][c.get("page_number")].append(c)
    out = {}
    for fid, pages in by_doc.items():
        rows = []
        for page, cs in pages.items():
            cs.sort(key=lambda c: c["chunk_index"])
            lines: list[str] = []
            for c in cs:
                nxt = c["text"].split("\n")
                k = min(len(lines), len(nxt))
                while k and lines[-k:] != nxt[:k]:
                    k -= 1
                lines.extend(nxt[k:])
            rows.append((page, cs[0].get("section_label") or "page", "\n".join(lines), cs[0]["chunk_index"]))
        rows.sort(key=lambda r: r[3])
        out[fid] = [(p, label, text) for p, label, text, _ in rows]
    return out


DOC_FIELDS = ("document_id", "file_id", "file_name", "folder_path", "source_url", "branch", "semester",
              "subject", "subject_code", "academic_year", "study_year", "unit", "chapter", "doc_type",
              "source_type", "source_path", "source_file_hash", "approved", "embedding_model",
              "embedding_dimensions")


def rechunk(chunks: list[dict], settings) -> list[dict]:
    from app.ingestion.chunker import chunk_pages
    from app.ingestion.loader import Page
    from app.ingestion.metadata import content_hash
    first = {}
    for c in chunks:
        first.setdefault(c["file_id"], c)
    out = []
    for fid, pages in reconstruct_pages(chunks).items():
        base = {k: first[fid].get(k) for k in DOC_FIELDS}
        new = chunk_pages([Page(text=t, page_number=p, label=lbl) for p, lbl, t in pages],
                          settings.chunk_target_tokens, settings.chunk_overlap_tokens,
                          getattr(settings, "chunk_max_tokens", None))
        for ch in new:
            extra = {k: v for k, v in vars(ch).items() if k not in ("text", "page_number", "label", "heading",
                                                                    "chunk_index")}
            out.append({**base, **extra, "_id": f"{fid}:re:{ch.chunk_index}", "chunk_index": ch.chunk_index,
                        "page_number": ch.page_number, "heading": ch.heading, "section_label": ch.label,
                        "text": ch.text, "content_hash": content_hash(ch.text), "version": 0})
    return out


# --- gold ---------------------------------------------------------------------------------------------
def resolve_gold(dataset: dict, chunks: list[dict], analytics_index) -> dict[str, dict]:
    page_text = defaultdict(list)
    for c in sorted(chunks, key=lambda c: c["chunk_index"]):
        page_text[page_key(c)].append(c["text"])
    page_text = {k: flat("\n".join(v)) for k, v in page_text.items()}
    paths = {page_key(c): c.get("source_path") for c in chunks}
    gold = {}
    for q in dataset["queries"]:
        rel = set()
        if q.get("evidence"):
            ev = re.compile(q["evidence"], re.I)
            ex = re.compile(q["exclude"], re.I) if q.get("exclude") else None
            for k, t in page_text.items():
                if ev.search(t) and not (ex and ex.search(t)):
                    rel.add(k)
        elif q.get("papers"):
            spec = q["papers"]
            for p in analytics_index.papers.values():
                if p.subject != spec.get("subject"):
                    continue
                if spec.get("exam_type") and p.exam_type != spec["exam_type"]:
                    continue
                for s in p.sources:
                    for pg in s["pages"]:
                        if (s["file_id"], pg) in page_text:
                            rel.add((s["file_id"], pg))
        gold[q["id"]] = {"pages": rel, "docs": {d for d, _ in rel}, "groups": copy_groups(rel, page_text),
                         "review": sorted(f"{paths.get(k)} | p{k[1]}" for k in rel)}
    return gold


def copy_groups(pages: set, page_text: dict, threshold: float = 0.5) -> dict:
    """page -> group id, where a group is a set of near-identical pages (the same paper page copied into
    several compilation files, or re-scanned). Lets recall count distinct content once."""
    from benchmarks.metrics import jaccard, shingles
    keys = sorted(pages, key=str)
    sh = {k: shingles(page_text[k]) for k in keys}
    parent = {k: k for k in keys}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if jaccard(sh[a], sh[b]) >= threshold:
                parent[find(a)] = find(b)
    return {k: str(find(k)) for k in keys}


# --- query embeddings -----------------------------------------------------------------------------------
class CachedEmbedder:
    """Query/document embeddings with a JSON cache in the snapshot folder; Gemini only with --allow-gemini."""

    def __init__(self, cache_path: Path, allow_remote: bool):
        self.cache_path = cache_path
        self.cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
        self.allow_remote = allow_remote
        self._real = None
        self.remote_calls = 0
        self.model, self.dimensions = "gemini-embedding-2", 768

    def _client(self):
        if self._real is None:
            from app.config.settings import Settings
            from app.embeddings.gemini_embedder import GeminiEmbedder
            # An exported --src tree has no .env of its own; the key always comes from this checkout.
            self._real = GeminiEmbedder(Settings(_env_file=str(REPO / ".env")))
        return self._real

    def embed_query(self, text: str) -> list[float]:
        key = f"q|{text}"
        if key not in self.cache:
            if not self.allow_remote:
                from app.embeddings.gemini_embedder import EmbeddingError
                raise EmbeddingError("query embedding not cached (use --allow-gemini)")
            self.cache[key] = self._client().embed_query(text)
            self.remote_calls += 1
            self.save()
        return self.cache[key]

    def embed_documents(self, items: list[tuple[str, str, str]]) -> dict[str, list[float]]:
        """items: (id, text, title). Returns id -> vector; uncached ones are embedded in one batched pass."""
        out, todo = {}, []
        for cid, text, title in items:
            key = f"d|{title}|{text}"
            if key in self.cache:
                out[cid] = self.cache[key]
            else:
                todo.append((cid, text, title, key))
        if todo:
            if not self.allow_remote:
                raise SystemExit(f"{len(todo)} document embeddings missing; rerun with --allow-gemini")
            vecs = self._client().embed_documents([t for _, t, _, _ in todo], [ti for _, _, ti, _ in todo])
            self.remote_calls += len(todo)
            for (cid, _, _, key), v in zip(todo, vecs):
                self.cache[key] = v
                out[cid] = v
            self.save()
        return out

    def save(self):
        self.cache_path.write_text(json.dumps(self.cache), encoding="utf-8")


# --- run ----------------------------------------------------------------------------------------------
def build_db(docs, chunks):
    import mongomock
    from app.vectorstore.mongo_client import CHUNKS, DOCUMENTS
    db = mongomock.MongoClient()["bench"]
    db[DOCUMENTS].insert_many([dict(d) for d in docs])
    db[CHUNKS].insert_many([dict(c) for c in chunks])
    return db


def install_engines(lex, vec, keyword: bool = True):
    import app.retrieval.hybrid_search as hs
    import app.retrieval.keyword_search as ks
    stats = {"text_fallback_calls": 0}

    # Newer code sends one required clause per term (with plural/singular variants); older code sent the
    # whole query with matchCriteria "all". The emulation follows whichever the code under test builds.
    groups_of = getattr(ks, "term_groups", None)

    def strict(db, query, limit, filters, index_name=None, phrase=None):
        return lex.strict(query, limit, {**filters, "approved": True},
                          groups=groups_of(query) if groups_of else None, phrase=phrase)

    def relaxed(db, query, limit, filters, index_name=None):
        return lex.relaxed(query, limit, {**filters, "approved": True}, min_terms=ks.RELAXED_MIN_TERMS,
                           groups=groups_of(query) if groups_of else None)

    def text_fallback(db, query, limit, filters):
        stats["text_fallback_calls"] += 1
        return []

    if not keyword:      # vector-only mode: the keyword leg finds nothing, so only the vector leg ranks
        strict = relaxed = lambda *a, **k: []
    ks._atlas_search, ks._atlas_search_relaxed, ks._text_fallback = strict, relaxed, text_fallback
    if vec is not None:
        hs.vector_search = lambda db, qv, limit=20, filters=None: vec.search(qv, limit, {**(filters or {}),
                                                                                         "approved": True})
        if hasattr(hs, "stored_vector_scores"):     # the snapshot DB holds no embeddings; score from the index
            hs.stored_vector_scores = lambda db, qv, rows: vec.scores(qv, [r["_id"] for r in rows])
    return stats


def evaluate(args) -> dict:
    from app.config.settings import Settings
    from app.analytics.index import build_index, cache as analytics_cache
    from app.retrieval.hybrid_search import hybrid_search
    from benchmarks import metrics as M
    from benchmarks.offline_engines import LexicalIndex, VectorIndex

    overrides = dict(kv.split("=", 1) for kv in args.set)
    settings = Settings(_env_file=None, environment="test", vector_search_enabled=args.vector or args.mode == "vector",
                        rag_text_search_index_name="rag_text_index_v2", link_visible=False, **overrides)
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    docs, stored_chunks, stored_vectors = load_snapshot(Path(args.snapshot))
    approved_docs = [d for d in docs if d.get("approved") and d.get("status") == "indexed"]
    ix = build_index(approved_docs, stored_chunks)
    gold = resolve_gold(dataset, stored_chunks, ix)
    analytics_cache._index, analytics_cache._built_generation = ix, analytics_cache._generation
    analytics_cache._checked_at = time.time() + 10 ** 9

    embedder = CachedEmbedder(Path(args.snapshot) / "embedding_cache.json", args.allow_gemini)
    chunks, vectors = stored_chunks, stored_vectors
    if args.rechunk:
        chunks = rechunk(stored_chunks, settings)
        vectors = {}
        if args.vector or args.mode == "vector":
            vectors = embedder.embed_documents([(c["_id"], c["text"], c["file_name"]) for c in chunks])
    db = build_db(docs, chunks)
    lex = LexicalIndex(chunks)
    vec = VectorIndex(chunks, vectors) if args.vector or args.mode == "vector" else None
    engine_stats = install_engines(lex, vec, keyword=args.mode != "vector")

    # page -> reconstructed papers, built here so the metric never depends on the code under test
    page_papers = defaultdict(list)
    for paper in ix.papers.values():
        for src in paper.sources:
            for pg in src["pages"]:
                page_papers[(src["file_id"], pg)].append(paper)

    rows = []
    for q in dataset["queries"]:
        g = gold[q["id"]]
        rel_pages, rel_docs = g["pages"], g["docs"]
        ev = re.compile(q["evidence"], re.I) if q.get("evidence") else None
        t0 = time.perf_counter()
        ranked = hybrid_search(db, embedder, q["query"], top_k=10, settings=settings)
        latency_ms = (time.perf_counter() - t0) * 1000
        k_portal = portal_top_k(q["query"])
        portal_out = hybrid_search(db, embedder, q["query"], top_k=k_portal, settings=settings)
        res = ranked["results"]
        keys = [(r["document_id"], r.get("page_number")) for r in res]
        docs_ranked = [r["document_id"] for r in res]
        delivered = portal_select(portal_out["results"])

        def session_year(r):
            """Year of the header-printed session of the one paper this page belongs to, else None."""
            papers = page_papers.get((r["document_id"], r.get("page_number")), [])
            if len(papers) != 1 or papers[0].session_source not in ("header", "header date"):
                return None
            m = re.search(r"(?:19|20)\d{2}", papers[0].session_label or papers[0].term or "")
            return m.group(0) if m else None

        eligible = [(r, y) for r in delivered if (y := session_year(r))]

        def supports(r):
            if (r["document_id"], r.get("page_number")) not in rel_pages:
                return False
            return bool(ev.search(flat(r["text"]))) if ev else True

        row = {
            "id": q["id"], "category": q["category"], "query": q["query"], "relevant_pages": len(rel_pages),
            "relevant_docs": len(rel_docs), "retrieval": ranked.get("retrieval", {}),
            "latency_ms": round(latency_ms, 1),
            "recall@5": M.capped_recall(keys, rel_pages, 5), "recall@10": M.capped_recall(keys, rel_pages, 10),
            "precision@5": M.precision(keys, rel_pages, 5) if rel_pages else None,
            "precision@10": M.precision(keys, rel_pages, 10) if rel_pages else None,
            "mrr": M.reciprocal_rank(keys, rel_pages), "ndcg@10": M.ndcg(keys, rel_pages, 10),
            "doc_recall@10": M.capped_recall(docs_ranked, rel_docs, 10),
            "distinct_recall@10": M.capped_recall([g["groups"].get(k) for k in keys],
                                                  set(g["groups"].values()), 10),
            "distinct_relevant": len(set(g["groups"].values())),
            "duplicate_rate@10": M.duplicate_rate([r["text"] for r in res]),
            "distinct_docs@10": len(set(docs_ranked)),
            "results": len(res),
            "portal_top_k": k_portal, "delivered": len(delivered),
            "delivered_chars": sum(len(r["text"]) for r in delivered),
            "delivered_truncated": sum(r["truncated"] for r in delivered),
            "delivered_support": sum(1 for r in delivered if supports(r)) if rel_pages else None,
            "delivered_evidence_hit": (any(supports(r) for r in delivered) if rel_pages else None),
            "delivered_precision": (sum(1 for r in delivered if supports(r)) / len(delivered)
                                    if rel_pages and delivered else (0.0 if rel_pages else None)),
            "delivered_distinct_docs": len({r["document_id"] for r in delivered}),
            "delivered_duplicate_rate": M.duplicate_rate([r["text"] for r in delivered]),
            "delivered_session_visible": (sum(1 for r, y in eligible if y in r["text"]) / len(eligible)
                                          if eligible else None),
            "intent": ranked.get("retrieval", {}).get("intent"),
            "match": ranked.get("retrieval", {}).get("match"),
            "top": [f"{r['document_name']} p{r.get('page_number')}" for r in res[:5]],
        }
        rows.append(row)

    metric_names = ["recall@5", "recall@10", "distinct_recall@10", "precision@5", "precision@10", "mrr", "ndcg@10", "doc_recall@10",
                    "duplicate_rate@10", "distinct_docs@10", "delivered", "delivered_chars", "delivered_truncated",
                    "delivered_support", "delivered_evidence_hit", "delivered_precision", "delivered_distinct_docs",
                    "delivered_duplicate_rate", "delivered_session_visible", "latency_ms"]

    def agg(rs):
        return {m: (round(M.mean(float(r[m]) for r in rs if r[m] is not None), 4)
                    if any(r[m] is not None for r in rs) else None) for m in metric_names} | {"queries": len(rs)}

    answerable = [r for r in rows if r["relevant_pages"]]
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    return {
        "label": args.label, "src": args.src or str(REPO), "mode": args.mode, "vector": args.vector,
        "rechunk": args.rechunk,
        "settings": {k: getattr(settings, k) for k in ("chunk_target_tokens", "chunk_overlap_tokens",
                                                      "vector_search_enabled")} | overrides,
        "corpus": {"documents": len(approved_docs), "chunks": len(chunks),
                   "chunk_chars_total": sum(len(c["text"]) for c in chunks),
                   "chunks_over_1800_chars": sum(len(c["text"]) > 1800 for c in chunks),
                   "embedded_chunks": len(vectors)},
        "engine": engine_stats, "gemini_remote_calls": embedder.remote_calls,
        "vector_fallbacks": sum("vector unavailable" in str(r["retrieval"].get("fusion", "")) for r in rows),
        "overall_answerable": agg(answerable), "by_category": {c: agg(rs) for c, rs in sorted(by_cat.items())},
        "queries": rows, "gold_review": {qid: g["review"] for qid, g in gold.items()},
    }


def validate_atlas(args) -> dict:
    """Live, read-only: compare the offline lexical emulation with the real Atlas index for each query."""
    from app.config.settings import get_settings
    from app.retrieval.keyword_search import keyword_search
    from app.vectorstore.mongo_client import get_db
    from benchmarks.offline_engines import LexicalIndex
    import app.retrieval.keyword_search as ks
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    _, chunks, _ = load_snapshot(Path(args.snapshot))
    db = get_db(get_settings())
    live = {}
    for q in dataset["queries"]:
        res, engine = keyword_search(db, q["query"], limit=20, filters={}, index_name="rag_text_index_v2")
        live[q["id"]] = ([str(r["_id"]) for r in res], engine)
    lex = LexicalIndex(chunks)
    install_engines(lex, None)
    rows, overlaps = [], []
    for q in dataset["queries"]:
        res, engine = keyword_search(None, q["query"], limit=20, filters={}, index_name="rag_text_index_v2")
        off = [str(r["_id"]) for r in res]
        lv, le = live[q["id"]]
        k = min(10, len(lv)) or None
        ov = (len(set(off[:10]) & set(lv[:10])) / k) if k else (1.0 if not off else 0.0)
        overlaps.append(ov)
        rows.append({"id": q["id"], "live_engine": le, "offline_engine": engine, "live_hits": len(lv),
                     "offline_hits": len(off), "top10_overlap": round(ov, 3),
                     "top1_same": bool(lv and off and lv[0] == off[0])})
    with_hits = [r for r in rows if r["live_hits"]]
    return {"mean_top10_overlap": round(sum(overlaps) / len(overlaps), 3),
            "same_hit_count": sum(r["live_hits"] == r["offline_hits"] for r in rows), "queries_total": len(rows),
            "top1_agreement_when_hits": round(sum(r["top1_same"] for r in with_hits) / max(1, len(with_hits)), 3),
            "queries": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--src", help="root of an exported app/ tree to benchmark instead of this checkout")
    ap.add_argument("--label", default="run")
    ap.add_argument("--vector", action="store_true", help="enable the vector leg (exact cosine); same as --mode hybrid")
    ap.add_argument("--mode", choices=["keyword", "vector", "hybrid"],
                    help="keyword-only, vector-only (keyword leg returns nothing) or hybrid; default keyword, or hybrid "
                         "with --vector")
    ap.add_argument("--rechunk", action="store_true", help="re-chunk the snapshot pages with --src's chunker")
    ap.add_argument("--allow-gemini", action="store_true")
    ap.add_argument("--validate-atlas", action="store_true")
    ap.add_argument("--set", action="append", default=[], help="Settings override KEY=VALUE")
    ap.add_argument("--out")
    args = ap.parse_args()
    args.mode = args.mode or ("hybrid" if args.vector else "keyword")
    args.vector = args.mode == "hybrid"
    # `python -m` puts the checkout first on sys.path; with --src, that tree's `app` package must win.
    sys.path[:] = [p for p in sys.path if p not in ("", ".") and Path(p).resolve() != REPO]
    sys.path.insert(0, str(REPO))
    if args.src:
        sys.path.insert(0, str(Path(args.src).resolve()))
    sys.stdout.reconfigure(encoding="utf-8")
    import logging
    logging.disable(logging.WARNING)
    result = validate_atlas(args) if args.validate_atlas else evaluate(args)
    text = json.dumps(result, ensure_ascii=False, indent=1, default=sorted)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    summary = {k: result[k] for k in ("label", "corpus", "overall_answerable", "gemini_remote_calls",
                                      "vector_fallbacks")
               if k in result} or {k: result[k] for k in ("mean_top10_overlap", "same_hit_count", "queries_total",
                                                 "top1_agreement_when_hits")}
    print(json.dumps(summary, indent=1, default=sorted))


if __name__ == "__main__":
    main()
