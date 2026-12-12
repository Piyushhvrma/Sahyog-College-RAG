"""Hybrid retrieval: embed -> vector search + keyword search -> weighted RRF -> boosts -> diverse, near-duplicate
free selection -> reading order -> query-focused passages (with verified paper labels) -> top-k.

Every stage filters on approved=True; nothing here can return an unapproved chunk."""
import logging
import math
from typing import Any, Optional

from pymongo.database import Database
from pymongo.errors import OperationFailure

from app.analytics.display import extraction_quality
from app.config.settings import Settings, get_settings
from app.embeddings.gemini_embedder import EmbeddingError, EmbeddingUnavailableError, GeminiEmbedder
from app.ingestion.metadata import (extract_academic_year, extract_branch, extract_doc_type,
                                    extract_semester)
from app.rag.intent import detect_intent, per_doc_limit
from app.rag.query_rewriter import rewrite_query
from app.retrieval.keyword_search import keyword_search
from app.retrieval.passages import focus, jaccard, passage_question_numbers, query_terms, shingles
from app.retrieval.rrf import rrf_fuse
from app.retrieval.safety import instruction_like, neutralize
from app.vectorstore.mongo_client import CHUNKS
from app.vectorstore.vector_search import build_filter, vector_search

log = logging.getLogger(__name__)
BOOST = 0.15          # relative boost per metadata field matching a hint in the query
MAX_PER_DOC = 3
RRF_K = 60
MARGIN_RANK = 20     # semantic-only answers: top-1 score compared with the score at this rank
EXAM_TYPE_LABELS = {"mid": "Mid-semester", "end": "End-semester", "class test": "Class test",
                    "supplementary": "Supplementary"}
TRUSTED_SOURCES = {"header", "header date", "course code"}


def query_hints(query: str) -> dict[str, Any]:
    """Soft hints parsed from the question text (used as boosts, not hard filters)."""
    words = [w for w in query.replace("/", " ").split()]
    return {k: v for k, v in {
        "branch": extract_branch(words),
        "semester": extract_semester(query),
        "academic_year": extract_academic_year(query),
        "doc_type": extract_doc_type("", query),
    }.items() if v is not None}


def apply_boosts(results: list[dict], hints: dict[str, Any]) -> list[dict]:
    if not hints:
        return results
    for r in results:
        matches = sum(1 for k, v in hints.items() if r.get(k) == v)
        r["_final"] = r["_rrf"] * (1 + BOOST * matches)
        r["_boosts"] = matches
    results.sort(key=lambda r: r["_final"], reverse=True)
    return results


def _near_duplicate(r: dict, kept: list[frozenset], threshold: Optional[float]) -> bool:
    """True when r's text overlaps an already selected result at least `threshold` (word-trigram Jaccard):
    the same page copied into another compilation, or an OCR re-scan of it."""
    if threshold is None or threshold >= 1.0:
        return False
    if "_shingles" not in r:
        r["_shingles"] = shingles(r.get("text") or "")
    return any(jaccard(r["_shingles"], k) >= threshold for k in kept)


def dedupe(results: list[dict], max_per_doc: int = MAX_PER_DOC,
           near_duplicate_threshold: Optional[float] = None, skipped: Optional[list] = None) -> list[dict]:
    seen_hash: set[str] = set()
    per_doc: dict[str, int] = {}
    kept: list[frozenset] = []
    out = []
    for r in results:
        h = r.get("content_hash")
        if h and h in seen_hash:
            continue
        d = r.get("document_id", "")
        if per_doc.get(d, 0) >= max_per_doc:
            continue
        if _near_duplicate(r, kept, near_duplicate_threshold):
            if skipped is not None:
                skipped.append(r)
            continue
        if h:
            seen_hash.add(h)
        if near_duplicate_threshold is not None:
            kept.append(r.setdefault("_shingles", shingles(r.get("text") or "")))
        per_doc[d] = per_doc.get(d, 0) + 1
        out.append(r)
    return out


def select_results(results: list[dict], top_k: int, max_per_doc: int = MAX_PER_DOC,
                   near_duplicate_threshold: Optional[float] = None,
                   skipped: Optional[list] = None) -> list[dict]:
    """Diverse-first selection that backfills to top_k.

    The per-document cap keeps one document from crowding out others, but when few documents
    match (e.g. a subject with a single approved notes file) the cap alone discarded relevant
    chunks: 9 keyword hits from DS U4.pdf became 3 results. Remaining ranked, non-duplicate
    chunks now fill the leftover slots. Near-duplicates (the same page in several compilations)
    never fill a slot: they would spend the answer's context budget on repeated text."""
    selected = dedupe(results, max_per_doc, near_duplicate_threshold, skipped)[:top_k]
    if len(selected) < top_k:
        chosen = {id(r) for r in selected}
        skipped_ids = {id(r) for r in (skipped or [])}
        seen_hash = {r.get("content_hash") for r in selected if r.get("content_hash")}
        kept = [r["_shingles"] for r in selected if "_shingles" in r]
        for r in results:
            if len(selected) >= top_k:
                break
            h = r.get("content_hash")
            if id(r) in chosen or id(r) in skipped_ids or (h and h in seen_hash):
                continue
            if _near_duplicate(r, kept, near_duplicate_threshold):
                if skipped is not None:
                    skipped.append(r)
                continue
            if h:
                seen_hash.add(h)
            if near_duplicate_threshold is not None:
                kept.append(r["_shingles"])
            selected.append(r)
    return selected


def order_for_reading(results: list[dict]) -> list[dict]:
    """Group the selected chunks by document (best-ranked document first) and keep each
    document's chunks in page/chunk order, so passages read like the original notes."""
    doc_rank: dict[str, int] = {}
    for position, r in enumerate(results):
        doc_rank.setdefault(r.get("document_id", ""), position)

    def key(r: dict) -> tuple:
        page = r.get("page_number")
        index = r.get("chunk_index")
        return (
            doc_rank[r.get("document_id", "")],
            page if isinstance(page, int) else float("inf"),
            index if isinstance(index, int) else float("inf"),
        )

    return sorted(results, key=key)


def paper_label(index, r: dict) -> tuple[Optional[str], Optional[dict]]:
    """The subject / exam / session printed in the header of the paper this page belongs to, from the PYQ
    analytics index. Only header-read fields (or a subject mapped from the printed course code) are used,
    and only when the page belongs to exactly one reconstructed paper; otherwise no label."""
    if index is None:
        return None, None
    papers = index.papers_at(r.get("document_id") or r.get("file_id"), r.get("page_number"))
    if len(papers) != 1:
        return None, None
    p = papers[0]
    subject = p.subject if p.subject_source in TRUSTED_SOURCES else None
    exam = EXAM_TYPE_LABELS.get(p.exam_type) if p.exam_type_source in TRUSTED_SOURCES else None
    session = (p.session_label or p.term) if p.session_source in TRUSTED_SOURCES else None
    code = p.course_code
    parts = [f"{subject} ({code})" if subject and code else subject or code, exam, session]
    parts = [x for x in parts if x]
    if not parts:
        return None, None
    meta = {"paper_id": p.id, "subject": subject, "course_code": code, "exam_type": p.exam_type if exam else None,
            "session": session, "source": "printed paper header"}
    return f"[Paper header: {' · '.join(parts)}]", {k: v for k, v in meta.items() if v}


def shape_passage(r: dict, terms: list[str], settings: Settings, index=None) -> dict:
    """Copy of r whose text fits the passage budget, focused on the query, with a paper label line."""
    label, paper = paper_label(index, r) if settings.passage_paper_labels else (None, None)
    budget = settings.passage_max_chars - (len(label) + 1 if label else 0)
    text, excerpt = focus(r.get("text") or "", terms, budget)
    out = dict(r)
    out["text"] = f"{label}\n{text}" if label else text
    out["_excerpt"], out["_paper"] = excerpt, paper
    out["_question_numbers"] = passage_question_numbers(text)
    out["text"], defused = neutralize(out["text"])
    out["_untrusted"] = defused or instruction_like(out["text"])
    return out


def to_source(r: dict, link_visible: bool) -> dict:
    meta_keys = ("branch", "semester", "subject", "subject_code", "academic_year", "doc_type",
                 "study_year", "unit", "chapter", "folder_path", "source_path", "source_type",
                 "heading", "chunk_index", "content_hash", "file_id")
    metadata = {k: r.get(k) for k in meta_keys if r.get(k) is not None}
    metadata["approved"] = bool(r.get("approved"))
    if r.get("_question_numbers"):
        metadata["question_numbers"] = r["_question_numbers"]
    if r.get("_excerpt"):
        metadata["excerpt"] = r["_excerpt"]
    if r.get("_paper"):
        metadata["paper"] = r["_paper"]
    # Flag noisy extracted text instead of silently trusting it. Chunks indexed before the ingestion-time flag
    # existed are scored here from their text (cheap: one pass over the tokens), OCR or not: scanned PDFs
    # with a poor embedded text layer are as noisy as OCR pages (199 approved text-layer chunks measured so).
    quality = r.get("extraction_quality")
    if quality is None:
        quality = extraction_quality(r.get("text") or "")
    if quality != "good":
        metadata["extraction_quality"] = quality
    if r.get("_untrusted"):
        metadata["instruction_like_content"] = True     # document text addressed to an AI: data, not orders
    return {
        "chunk_id": str(r["_id"]),
        "text": r["text"],
        "document_id": r.get("document_id", ""),
        "document_name": r.get("file_name") or r.get("document_name", ""),
        "page_number": r.get("page_number"),
        "source_url": r.get("source_url") if link_visible else None,
        "score": round(float(r.get("_final", r.get("_rrf", 0.0))), 6),
        "metadata": metadata,
    }


def _analytics_index():
    try:
        from app.analytics.index import cache
        return cache.peek()
    except Exception:  # noqa: BLE001 - labels are optional
        return None


def stored_vector_scores(db: Database, query_vector: list[float], rows: list[dict]) -> dict[Any, float]:
    """Atlas-style cosine score, (1 + cos) / 2, of each row's stored embedding against the query vector. Used for
    keyword hits the vector leg did not return; at most `candidates` approved chunks are read."""
    ids = [r["_id"] for r in rows]
    if not ids or not query_vector:
        return {}
    qn = math.sqrt(sum(x * x for x in query_vector)) or 1.0
    out = {}
    for c in db[CHUNKS].find({"_id": {"$in": ids}, "approved": True}, {"embedding": 1}):
        v = c.get("embedding") or []
        if len(v) != len(query_vector):
            continue
        vn = math.sqrt(sum(x * x for x in v)) or 1.0
        out[c["_id"]] = (1.0 + sum(a * b for a, b in zip(v, query_vector)) / (vn * qn)) / 2.0
    return out


def relevance_floor(db: Database, query_vector: list[float], kw_results: list[dict], kw_engine: str,
                    vec_results: list[dict], settings: Settings) -> tuple[list[dict], list[dict], int]:
    """Abstain from weak evidence instead of presenting nearest neighbours as sources.

    Vector search always returns the nearest chunks, even for a topic the corpus does not contain, and the relaxed
    keyword pass (two thirds of the terms) can match unrelated papers on generic words. So, when the vector leg ran:
      * a chunk matching every query term (Atlas strict pass or the phrase text index) is always kept;
      * a chunk matched only by the relaxed keyword pass is kept when its own vector score >= RELAXED_MIN_SCORE;
      * a chunk found only by the vector leg is kept when its score >= VECTOR_MIN_SCORE.
    When no keyword evidence survives (a purely semantic answer) and the vector leg returned at least MARGIN_RANK
    chunks, the best one must also stand out: top-1 minus the rank-20 score >= SEMANTIC_MIN_MARGIN. A flat profile
    means the question is close to everything (for example "NIT Raipur", printed in every paper header), not about
    any page. If nothing survives, the search returns no results and the portal uses its "not found in the approved
    college documents" path. Scores are Atlas vectorSearchScore for cosine; defaults were calibrated for gemini-embedding-2
    at 768 dimensions on this corpus (benchmarks/README.md)."""
    dropped: set = set()
    if kw_engine == "atlas_search_relaxed" and kw_results:
        scores = {r["_id"]: r["_vscore"] for r in vec_results if "_vscore" in r}
        missing = [r for r in kw_results if r["_id"] not in scores]
        if missing:
            scores.update(stored_vector_scores(db, query_vector, missing))
        kept = []
        for r in kw_results:
            score = scores.get(r["_id"])
            if score is not None and score < settings.relaxed_min_score:
                dropped.add(r["_id"])
            else:
                kept.append(r)            # no stored vector: keep, never hide content for missing data
        kw_results = kept
    kw_ids = {r["_id"] for r in kw_results}
    vec_kept = []
    for r in vec_results:
        if r["_id"] in dropped or (r["_id"] not in kw_ids and r.get("_vscore", 0.0) < settings.vector_min_score):
            dropped.add(r["_id"])
        else:
            vec_kept.append(r)
    if not kw_results and vec_kept and len(vec_results) >= MARGIN_RANK:
        ranked = sorted((r.get("_vscore", 0.0) for r in vec_results), reverse=True)
        if ranked[0] - ranked[MARGIN_RANK - 1] < settings.semantic_min_margin:
            dropped.update(r["_id"] for r in vec_kept)
            vec_kept = []
    return kw_results, vec_kept, len(dropped)


def match_strength(kw_engine: str, kw_hits: int, vec_hits: int) -> str:
    """How the results matched: all query terms, most terms, meaning only, or nothing."""
    if kw_hits and kw_engine in ("atlas_search", "text_index"):
        return "all_terms"
    if kw_hits and kw_engine == "atlas_search_relaxed":
        return "most_terms"
    if vec_hits:
        return "semantic_only"
    return "none"


def hybrid_search(db: Database, embedder: GeminiEmbedder, query: str, top_k: int = 5,
                  filters: dict[str, Any] | None = None, history: list[str] | None = None,
                  settings: Settings | None = None) -> dict[str, Any]:
    settings = settings or get_settings()
    rewritten = rewrite_query(query, history)
    intent = detect_intent(query)
    flt = dict(filters or {})
    flt["approved"] = True
    candidates = max(top_k * 4, 20)

    kw_results, kw_engine = keyword_search(
        db,
        rewritten,
        limit=candidates,
        filters=flt,
        index_name=settings.rag_text_search_index_name,
    )
    vec_results: list[dict] = []
    fusion = "keyword_only"
    weak_dropped = 0
    if settings.vector_search_enabled:
        # The vector leg is optional: a Gemini quota/rate-limit/transport failure or a missing
        # vector index must not take down college search when keyword hits are available.
        try:
            qvec = embedder.embed_query(rewritten)
            vec_results = vector_search(db, qvec, limit=candidates, filters=flt)
            kw_results, vec_results, weak_dropped = relevance_floor(db, qvec, kw_results, kw_engine,
                                                                    vec_results, settings)
            fusion = f"rrf(k={RRF_K})"
        except (EmbeddingError, OperationFailure, Exception) as exc:  # noqa: BLE001 - optional leg
            # (includes raw httpx transport errors, which the embedder does not wrap)
            # A pause after a recent failure was already logged once by the embedder.
            log.log(logging.INFO if isinstance(exc, EmbeddingUnavailableError) else logging.WARNING,
                    "Vector search unavailable (%s); using keyword results only.", type(exc).__name__)
            vec_results = []
            fusion = f"keyword_only (vector unavailable: {type(exc).__name__})"
    if vec_results:
        fused = rrf_fuse([vec_results, kw_results], k=RRF_K,
                         weights=[settings.rrf_vector_weight, settings.rrf_keyword_weight])
    else:
        fused = rrf_fuse([kw_results], k=RRF_K)
    fused = apply_boosts(fused, query_hints(query))
    skipped: list[dict] = []
    selected = select_results(fused, top_k, per_doc_limit(intent), settings.near_duplicate_threshold, skipped)
    final = order_for_reading(selected)
    terms = query_terms(rewritten)
    index = _analytics_index() if settings.passage_paper_labels else None
    shaped = [shape_passage(r, terms, settings, index) for r in final]
    return {
        "query": query,
        "rewritten_query": rewritten,
        "results": [to_source(r, settings.link_visible) for r in shaped],
        "retrieval": {"vector_hits": len(vec_results), "keyword_hits": len(kw_results),
                      "keyword_engine": kw_engine, "fusion": fusion, "intent": intent,
                      "match": match_strength(kw_engine, len(kw_results), len(vec_results)),
                      "near_duplicates_skipped": len(skipped), "weak_matches_dropped": weak_dropped,
                      "passages_focused": sum(1 for r in shaped if r.get("_excerpt")),
                      "paper_labels": sum(1 for r in shaped if r.get("_paper"))},
    }
