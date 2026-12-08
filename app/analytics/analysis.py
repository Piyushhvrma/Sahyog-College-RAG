"""Query functions over the analytics index. Every result is derived from the index (reproducible), counts
distinct papers (never files or chunks) and carries coverage/limitations plus real citations."""
import re
from collections import Counter, defaultdict
from typing import Any, Optional

from app.analytics.catalog import BY_NAME, catalogue_summary, resolve_query
from app.analytics.display import present, with_display
from app.analytics.extract import content_words
from app.analytics.index import Index, Paper, _term_sort
from app.analytics.topics import is_curated, topic_patterns

TEACHER_STATEMENT = ("These documents can show question repetition across examinations, but they cannot establish "
                     "whether a particular teacher repeats questions.")
PRIORITY_NOTE = ("Priority reflects how many past papers contained each topic (historical coverage). It is not a "
                 "prediction of future examination questions.")
NEAR_NOTE = ("Possible near-repeats are detected automatically from wording; they are not confirmed and are never "
             "counted as exact repeats. Read both questions before relying on them.")
MAX_LIMIT = 50


def _bounded(limit: Optional[int], default: int = 10) -> int:
    return max(1, min(int(limit or default), MAX_LIMIT))


# ------------------------------------------------------------------------------------------------------
def resolve(filters: dict) -> dict:
    """Subjects in scope: an exact catalogue name, or the subject named in free text (aliases, abbreviations,
    OCR/typo tolerant), or a family ("physics") -> all members."""
    name = filters.get("subject")
    if name:
        if name in BY_NAME:
            from app.analytics.catalog import ABSENT_SUBJECTS
            absent = BY_NAME[name] in ABSENT_SUBJECTS
            return {"requested": name, "subjects": [name], "absent": absent, "match": "name", "candidates": [name]}
        return {"requested": name, "subjects": [], "absent": False, "match": "unknown subject", "candidates": []}
    text = filters.get("subject_query")
    if not text:
        return {"requested": None, "subjects": [], "absent": False, "match": None, "candidates": []}
    r = resolve_query(text)
    subjects = [r["subject"]] if r["subject"] else (r["candidates"] if r["match"] == "family" else [])
    return {"requested": text, "subjects": subjects, "absent": r["absent"], "match": r["match"],
            "candidates": r["candidates"]}


def _in_branch(p: Paper, branch: Optional[str]) -> bool:
    if not branch:
        return True
    return branch in p.branches or (p.first_year and not p.branches)


def scope(index: Index, filters: dict, resolution: Optional[dict] = None):
    """Papers matching subject/branch/semester/year/exam filters, plus what the filters excluded."""
    resolution = resolution if resolution is not None else resolve(filters)
    subjects = set(resolution["subjects"])
    branch, semester = filters.get("branch"), filters.get("semester")
    year, exam = filters.get("year"), filters.get("exam_type")
    papers, excluded_unknown_year = [], 0
    for p in index.papers.values():
        if (resolution["requested"] is not None or filters.get("subject")) and p.subject not in subjects:
            continue
        if not _in_branch(p, branch):
            continue
        if semester and p.semester != semester:
            continue
        if exam and p.exam_type != exam:
            continue
        if year:
            if p.year is None:
                excluded_unknown_year += 1
                continue
            if p.year != year:
                continue
        papers.append(p)
    return papers, {"papers_without_known_session_excluded_by_year_filter": excluded_unknown_year}


def coverage(index: Index, papers: list[Paper], extra: Optional[dict] = None) -> dict:
    qs = [q for p in papers for q in p.questions]
    out = {
        "approved_documents_indexed": index.stats["approved_documents"],
        "documents_without_extractable_questions": index.stats["documents_without_questions"],
        "complete_corpus_scan": True,
        "papers_in_scope": len(papers),
        "papers_in_scope_with_known_session": sum(1 for p in papers if p.term),
        "questions_in_scope": len(qs),
        "questions_in_scope_with_unknown_session": sum(1 for q in qs if not index.papers[q.paper_id].term),
        "questions_in_scope_uncertain_extraction": sum(1 for q in qs if q.uncertain),
        "papers_without_page_numbers": sum(1 for p in papers if p.questions and all(q.page is None for q in p.questions)),
        "index_built_at": index.built_at,
        "limitations": [
            "Questions are extracted from OCR text; some are merged or missed, so counts are lower bounds.",
            "Repeats are counted only between papers with a known, different exam session (or a known mid-sem "
            "and end-sem of the same session); papers with an unknown session are excluded from repeat counts.",
            "Copies of the same paper stored in several files are merged and counted once.",
        ],
    }
    if extra:
        out.update(extra)
    return out


def _session_range(papers: list[Paper]) -> Optional[dict]:
    terms = sorted({p.term for p in papers if p.term}, key=_term_sort)
    return {"first": terms[0], "latest": terms[-1], "sessions": terms} if terms else None


def _sample_questions(index: Index, p: Paper, n: int = 5) -> list[dict]:
    qs = [q for q in p.questions if not q.uncertain] or p.questions
    return [with_display({"text": q.text, **index.citation(q)}) for q in qs[:n]]


# ------------------------------------------------------------------------------------------------------
def overview(index: Index, filters: dict) -> dict:
    papers, extra = scope(index, {k: v for k, v in filters.items() if k not in ("subject", "subject_query")},
                          {"requested": None, "subjects": [], "absent": False, "match": None, "candidates": []})
    grid = defaultdict(lambda: Counter())
    for p in papers:
        key = "First year (common)" if p.first_year else (", ".join(sorted(p.branches)) or "Branch not stated")
        grid[key][str(p.semester or "unknown")] += 1
    return {"stats": {k: v for k, v in index.stats.items()},
            "papers_by_branch_and_semester": {b: dict(c) for b, c in sorted(grid.items())},
            "coverage": coverage(index, papers, extra)}


def subjects(index: Index, filters: dict, limit: Optional[int] = None) -> dict:
    papers, extra = scope(index, {k: v for k, v in filters.items() if k not in ("subject", "subject_query")},
                          {"requested": None, "subjects": [], "absent": False, "match": None, "candidates": []})
    groups = defaultdict(list)
    for p in papers:
        groups[p.subject].append(p)
    catalogue = {c["name"]: c for c in catalogue_summary()}
    rows = []
    for subject, ps in groups.items():
        if subject is None:
            continue
        sources = Counter(p.subject_source for p in ps)
        rows.append({
            "subject": subject, "papers": len(ps), "papers_with_known_session": sum(1 for p in ps if p.term),
            "sessions": _session_range(ps),
            "branches": sorted({b for p in ps for b in p.branches}) + (["First year (common)"] if any(
                p.first_year for p in ps) else []),
            "semesters": sorted({p.semester for p in ps if p.semester}),
            "exam_types": dict(Counter(p.exam_type or "unknown" for p in ps)),
            "match_evidence": dict(sources),
            "mapping_confidence": catalogue.get(subject, {}).get("confidence", "high"),
            "mapping_note": catalogue.get(subject, {}).get("note", ""),
            "header_variants": sorted({p.subject_header for p in ps if p.subject_header})[:5],
        })
    rows.sort(key=lambda r: (-r["papers"], r["subject"]))
    n = _bounded(limit, 300) if limit else len(rows)
    return {"subjects": rows[:n], "total_subjects": len(rows),
            "papers_without_identified_subject": len(groups.get(None, [])),
            "coverage": coverage(index, papers, extra)}


def papers(index: Index, filters: dict, include_questions: bool = True, limit: Optional[int] = None,
           offset: int = 0) -> dict:
    res = resolve(filters)
    ps, extra = scope(index, filters, res)
    ps.sort(key=lambda p: (_term_sort(p.term), p.exam_type or "", p.id), reverse=True)
    n = _bounded(limit, 10)
    page = ps[offset:offset + n]
    items = []
    for p in page:
        item = index.paper_summary(p)
        if include_questions:
            item["sample_questions"] = _sample_questions(index, p)
        items.append(item)
    out = {"resolution": res, "total_papers": len(ps), "offset": offset, "papers": items,
           "coverage": coverage(index, ps, extra)}
    if not ps:
        out["no_match_reason"] = _no_match_reason(index, filters, res)
        out["related_questions"] = related_questions(index, filters, res)
    return out


def _no_match_reason(index: Index, filters: dict, res: dict) -> str:
    if res["absent"]:
        return (f"No approved paper for {res['subjects'][0]} exists in the corpus "
                f"({index.stats['approved_documents']} approved documents searched).")
    if res["requested"] and not res["subjects"]:
        return "The subject could not be identified in the subject catalogue."
    if res["subjects"]:
        any_subject = [p for p in index.papers.values() if p.subject in set(res["subjects"])]
        if any_subject:
            sems = sorted({p.semester for p in any_subject if p.semester})
            branches = sorted({b for p in any_subject for b in p.branches})
            return (f"Papers for {', '.join(res['subjects'])} exist, but none match the other filters "
                    f"(available semesters: {sems or 'unknown'}; branches: {branches or 'first-year common'}).")
    return "No approved paper matches these filters."


def related_questions(index: Index, filters: dict, res: dict, n: int = 8) -> list[dict]:
    """Questions from OTHER subjects that mention the requested subject's key phrases; labelled related."""
    phrases = []
    for name in res["subjects"] or []:
        s = BY_NAME.get(name)
        if s:
            phrases += [k.lower() for k in s.keywords] + [a.lower() for a in s.aliases]
    if not phrases and res["requested"]:
        words = [w for w in content_words(res["requested"]) if w not in {"pyqs", "pyq", "papers", "sem"}]
        phrases = [" ".join(words)] if words else []
    phrases = [p for p in dict.fromkeys(phrases) if len(p) > 3]
    out, seen = [], set()
    for p in index.papers.values():
        for q in p.questions:
            # OCR-merged fragments mention a phrase only incidentally; copies of one question appear once.
            if q.uncertain or q.norm in seen:
                continue
            low = q.text.lower()
            hit = next((ph for ph in phrases if re.search(rf"\b{re.escape(ph)}", low)), None)
            if hit and p.subject not in set(res["subjects"] or []):
                seen.add(q.norm)
                out.append(with_display({"text": q.text, "matched_phrase": hit, "relation": "related (not from a "
                                         "paper of the requested subject)", **index.citation(q)}))
    # Strongest phrases first (a subject's own name before loose keywords such as "middleware").
    rank = {ph: i for i, ph in enumerate(sorted(phrases, key=lambda ph: (ph not in {a.lower() for name in
            res["subjects"] or [] for a in (BY_NAME[name].aliases if name in BY_NAME else ())}, phrases.index(ph))))}
    out.sort(key=lambda r: (rank.get(r["matched_phrase"], 99), _term_sort(r["term"])))
    return out[:n]


def questions(index: Index, filters: dict, text: Optional[str] = None, topic: Optional[str] = None,
              limit: Optional[int] = None, offset: int = 0) -> dict:
    res = resolve(filters)
    ps, extra = scope(index, filters, res)
    if filters.get("paper_id"):
        ps = [p for p in ps if p.id == filters["paper_id"]]
    words = [w for w in content_words(text or "") if w not in {"questions", "question", "pyqs", "pyq", "papers"}]
    topic_rx = None
    if topic:
        for name in res["subjects"] or {p.subject for p in ps}:
            topic_rx = topic_rx or next((rx for label, rx in topic_patterns(name or "") if label == topic), None)
        topic_rx = topic_rx or re.compile(re.escape(topic), re.I)
    hits = []
    for p in ps:
        for q in p.questions:
            low = q.text.lower()
            if words and not all(re.search(rf"\b{re.escape(w)}", low) for w in words):
                continue
            if topic_rx and not topic_rx.search(q.text):
                continue
            hits.append((p, q))
    hits.sort(key=lambda pq: _term_sort(pq[0].term), reverse=True)
    n = _bounded(limit, 15)
    return {"resolution": res, "total_questions": len(hits), "offset": offset,
            "distinct_papers": len({p.id for p, _ in hits}),
            "questions": [with_display({"text": q.text, "uncertain_extraction": q.uncertain, **index.citation(q)})
                          for p, q in hits[offset:offset + n]],
            "coverage": coverage(index, ps, extra)}


def _row_in_scope(row_citations: list[dict], allowed: set) -> bool:
    return any(c["paper_id"] in allowed for c in row_citations)


def repeats(index: Index, filters: dict, kind: str = "all", limit: Optional[int] = None) -> dict:
    res = resolve(filters)
    ps, extra = scope(index, filters, res)
    allowed = {p.id for p in ps}
    n = _bounded(limit, 10)
    exact = [r for r in index.exact if _row_in_scope(r["citations"], allowed)]
    changed = [r for r in index.changed if _row_in_scope(r["citations"], allowed)]
    near = [r for r in index.near if r["a"]["paper_id"] in allowed or r["b"]["paper_id"] in allowed]
    topic = topics(index, filters, limit=5) if kind in ("all", "topics") else None
    dated = [p for p in ps if p.term]
    out = {
        "resolution": res,
        "summary": {
            "papers_compared": len(dated), "papers_in_scope": len(ps),
            "sessions_compared": len({p.term for p in dated}),
            "exact_repeats": len(exact), "changed_value_repeats": len(changed), "possible_near_repeats": len(near),
            "conclusion": _repeat_conclusion(len(exact), len(changed), len(near), len(dated)),
        },
        "exact": [_fmt_repeat(r) for r in exact[:n]] if kind in ("all", "exact") else [],
        "changed_values": [_fmt_repeat(r) for r in changed[:n]] if kind in ("all", "exact", "changed") else [],
        "possible_near": [{**r, "a": with_display(r["a"]), "b": with_display(r["b"])} for r in near[:n]]
        if kind in ("all", "near") else [],
        "near_note": NEAR_NOTE,
        "recurring_topics": topic["topics"] if topic else [],
        "teacher_attribution": {"available": False, "statement": TEACHER_STATEMENT},
        "coverage": coverage(index, ps, extra),
    }
    return out


def _fmt_repeat(r: dict) -> dict:
    occ = [{"session": t, "exam_type": e} for t, e in r["occasions"]]
    seen, cites = set(), []
    for c in r["citations"]:
        key = (c["file_name"], c["page"], c["session"])
        if key not in seen:
            seen.add(key)
            cites.append(c)
    shown = present(r.get("text") or (r.get("texts") or [""])[0])
    return {**{k: v for k, v in r.items() if k not in ("occasions", "citations")}, "appeared_in": occ,
            "distinct_examinations": len(occ), "citations": cites[:6],
            "display_text": shown["display_text"], "ocr_quality": shown["ocr_quality"]}


def _repeat_conclusion(exact: int, changed: int, near: int, dated: int) -> str:
    if dated < 2:
        return "Not enough papers with a known exam session to establish a repetition pattern."
    if exact == 0 and changed == 0:
        base = "No exact repeated question was found across distinct examinations in scope"
    else:
        base = f"Exact repetition is limited: {exact + changed} question(s) re-appeared in a later examination"
    tail = f"; {near} possible near-repeat pair(s) need manual checking" if near else ""
    return f"{base} ({dated} papers with a known session compared){tail}."


def topics(index: Index, filters: dict, limit: Optional[int] = None) -> dict:
    res = resolve(filters)
    ps, extra = scope(index, filters, res)
    by_subject = defaultdict(list)
    for p in ps:
        if p.subject and p.questions:
            by_subject[p.subject].append(p)
    rows = []
    n = _bounded(limit, 10)
    for subject, sps in by_subject.items():
        if is_curated(subject):
            counts = defaultdict(list)
            for p in sps:
                for label, q in p.topics.items():
                    counts[label].append((p, q))
            patterns = dict(topic_patterns(subject))
            for label, hits in counts.items():
                if len(hits) >= 2:
                    rows.append(_topic_row(index, subject, label, hits, len(sps), "curated topic", patterns.get(label)))
        else:
            for phrase, k in index.auto_phrases.get(subject, [])[:5]:
                hits = [(p, next(q for q in p.questions if phrase in " ".join(content_words(q.text))))
                        for p in sps if any(phrase in " ".join(content_words(q.text)) for q in p.questions)]
                if len(hits) >= 3:
                    rows.append(_topic_row(index, subject, phrase, hits, len(sps), "automatic key phrase"))
    rows.sort(key=lambda r: (-r["papers"], r["subject"], r["topic"]))
    return {"resolution": res, "topics": rows[:n] if not res["subjects"] else rows,
            "curated_subjects": sorted(s for s in by_subject if is_curated(s)),
            "note": "Topic recurrence counts distinct papers containing the topic; it is not a repeated-question count.",
            "coverage": coverage(index, ps, extra)}


VISIBLE_CHARS = 120


def _topic_row(index: Index, subject: str, label: str, hits: list, total: int, kind: str, rx=None) -> dict:
    terms = sorted({p.term for p, _ in hits if p.term}, key=_term_sort)

    def visible(q) -> bool:
        m = rx.search(q.text) if rx else None
        return m is None or m.start() <= VISIBLE_CHARS

    # Examples: cleanly extracted, topic visible in the displayed opening, most recent first.
    examples = sorted(hits, key=lambda h: (not h[1].uncertain, visible(h[1]), _term_sort(h[0].term)), reverse=True)[:2]

    def shown(q) -> str:
        """The stored question text, starting shortly before the topic words when they occur late (a real
        substring of the question, marked with a leading ellipsis), so the example shows why it counts."""
        m = rx.search(q.text) if rx else None
        if m is None or m.start() <= 60:
            return q.text
        start = q.text.rfind(" ", 0, max(0, m.start() - 40)) + 1
        return "…" + q.text[start:]
    return {"subject": subject, "topic": label, "kind": kind, "papers": len(hits), "papers_total": total,
            "coverage_pct": round(100 * len(hits) / max(1, total)), "sessions": terms,
            "latest_session": terms[-1] if terms else None,
            "examples": [with_display({"text": shown(q), **index.citation(q)}) for _, q in examples]}


def priorities(index: Index, filters: dict) -> dict:
    res = resolve(filters)
    t = topics(index, filters)
    ps, extra = scope(index, filters, res)
    eligible = [p for p in ps if p.questions]
    rows = []
    for r in t["topics"]:
        pct = r["coverage_pct"]
        rows.append({**r, "priority": "High coverage" if pct >= 60 else "Medium coverage" if pct >= 35
                     else "Lower coverage"})
    insufficient = len(eligible) < 3
    return {"resolution": res, "eligible_papers": len(eligible), "topics": rows,
            "insufficient_data": insufficient,
            "note": PRIORITY_NOTE + (" Fewer than 3 papers are available, so these priorities are weak."
                                     if insufficient else ""),
            "curated": bool(res["subjects"]) and all(is_curated(s) for s in res["subjects"]),
            "coverage": coverage(index, ps, extra)}


def compare(index: Index, filters: dict) -> dict:
    res = resolve(filters)
    ps, extra = scope(index, filters, res)
    by_term = defaultdict(list)
    for p in ps:
        by_term[p.term].append(p)
    rows = []
    for term in sorted((t for t in by_term if t), key=_term_sort):
        tps = by_term[term]
        topics_here = Counter(label for p in tps for label in p.topics)
        rows.append({"session": term, "papers": len(tps),
                     "exam_types": dict(Counter(p.exam_type or "unknown" for p in tps)),
                     "questions": sum(len(p.questions) for p in tps),
                     "subjects": sorted({p.subject for p in tps if p.subject}),
                     "topics": [label for label, _ in topics_here.most_common(8)],
                     "files": sorted({s["file_name"] for p in tps for s in p.sources})[:6]})
    unknown = by_term.get(None, [])
    return {"resolution": res, "sessions": rows,
            "papers_with_unknown_session": len(unknown),
            "unknown_session_files": sorted({s["file_name"] for p in unknown for s in p.sources})[:10],
            "coverage": coverage(index, ps, extra)}


def catalogue(index: Index) -> dict:
    present = Counter(p.subject for p in index.papers.values() if p.subject)
    return {"subjects": [{**c, "papers": present.get(c["name"], 0)} for c in catalogue_summary()]}
