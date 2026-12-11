"""In-memory PYQ analytics index, rebuilt lazily from projected reads of APPROVED documents and chunks.

Pipeline (pure function `build_index`, so it is testable without MongoDB):
1. Per document, walk pages in order; a printed exam header (catalogue subject or course code) starts a new
   paper when its subject/code/session/exam type differs from the current one. One file is never assumed to
   be one paper (compilations hold many).
2. Fill missing paper fields only from labelled sources: course-code map, document-wide single session,
   file name, academic year + semester parity. Unknown stays None.
3. Extract questions per paper (chunk-overlap duplicates removed), then merge copies of the same paper across
   files (same subject+session+exam with shared questions, or >= 3 and >= 50% identical questions).
4. Precompute exact / changed-values / possible near repeats across DISTINCT known sessions, and curated topic
   presence per paper.

`AnalyticsCache` keeps one index per process: rebuilt when the approved-document fingerprint changes (checked
at most every CHECK_INTERVAL_S), on explicit invalidate() (approval endpoint), and never by two threads at once."""
import difflib
import hashlib
import logging
import re
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Callable, Optional

from pymongo.errors import AutoReconnect, NetworkTimeout, ServerSelectionTimeoutError

from app.analytics.catalog import BY_NAME, match_header
from app.analytics.extract import (SUBJECT_HEADER, content_words, first_year_folder, folder_branch, folder_semester,
                                   header_fields, masked, normalize, read_course_code, read_exam_type,
                                   session_from_name, split_questions, subject_from_name)
from app.analytics.topics import is_curated, topic_patterns

log = logging.getLogger(__name__)
CHECK_INTERVAL_S = 300
NEAR_JACCARD = 0.60
NEAR_RATIO = 0.60
MIN_WORDS = 6
MIN_CONTENT = 4


@dataclass
class Question:
    id: str
    paper_id: str
    file_id: str
    file_name: str
    folder: str
    page: Optional[int]
    number: Optional[str]
    text: str
    norm: str
    masked: str
    content: frozenset
    uncertain: bool


@dataclass
class Paper:
    id: str
    subject: Optional[str] = None
    subject_header: Optional[str] = None
    subject_source: Optional[str] = None
    course_code: Optional[str] = None
    exam_type: Optional[str] = None
    exam_type_source: Optional[str] = None
    term: Optional[str] = None
    session_label: Optional[str] = None
    session_source: Optional[str] = None
    academic_year: Optional[str] = None
    semester: Optional[int] = None
    semester_source: Optional[str] = None
    branches: set = field(default_factory=set)
    branch_source: Optional[str] = None
    first_year: bool = False
    sources: list = field(default_factory=list)       # [{file_id, file_name, folder, pages:set}]
    questions: list = field(default_factory=list)     # [Question]
    segments: list = field(default_factory=list)      # [(page, text)] before question extraction
    copies_merged: int = 0
    topics: dict = field(default_factory=dict)        # label -> Question (first example)

    @property
    def year(self) -> Optional[int]:
        return int(self.term.split()[1]) if self.term else None

    def occasion(self):
        return (self.subject, self.term, self.exam_type)


def _term_sort(term: Optional[str]):
    if not term:
        return (9999, 9)
    season, year = term.split()
    return (int(year), 0 if season == "Spring" else 1)


def _citation(q: Question, paper: Paper) -> dict:
    return {"file_name": q.file_name, "folder": q.folder, "page": q.page, "question_number": q.number,
            "paper_id": paper.id, "subject": paper.subject, "session": paper.session_label or paper.term,
            "term": paper.term, "exam_type": paper.exam_type}


class Index:
    def __init__(self):
        self.papers: dict[str, Paper] = {}
        self.documents: dict[str, dict] = {}
        self.docs_without_questions: list[dict] = []
        self.exact: list[dict] = []
        self.changed: list[dict] = []
        self.near: list[dict] = []
        self.auto_phrases: dict[str, list] = {}
        self.stats: dict[str, Any] = {}
        self.built_at = time.time()
        self.build_seconds = 0.0
        self.fingerprint = ""
        self._pages: Optional[dict] = None

    def papers_at(self, file_id: str, page: Optional[int]) -> list["Paper"]:
        """Reconstructed papers that use this page of this file (several on a compilation page that ends one
        paper and starts the next). The map is built on first use; building it twice is harmless."""
        if self._pages is None:
            pages: dict = defaultdict(list)
            for paper in self.papers.values():
                for source in paper.sources:
                    for pg in source["pages"]:
                        pages[(source["file_id"], pg)].append(paper)
            self._pages = dict(pages)
        return self._pages.get((file_id, page), [])

    def citation(self, q: Question) -> dict:
        return _citation(q, self.papers[q.paper_id])

    def paper_summary(self, p: Paper) -> dict:
        return {"paper_id": p.id, "subject": p.subject, "subject_header": p.subject_header,
                "subject_source": p.subject_source, "course_code": p.course_code, "exam_type": p.exam_type,
                "exam_type_source": p.exam_type_source, "term": p.term, "session": p.session_label or p.term,
                "session_source": p.session_source, "academic_year": p.academic_year, "semester": p.semester,
                "semester_source": p.semester_source, "branches": sorted(p.branches), "first_year_common": p.first_year,
                "question_count": len(p.questions), "copies_merged": p.copies_merged,
                "files": [{"file_name": s["file_name"], "folder": s["folder"],
                           "pages": sorted(x for x in s["pages"] if x is not None) or None} for s in p.sources]}


# ------------------------------------------------------------------------------------------------------
def _pages(chunks: list[dict]):
    """(page_number, text) in reading order; DOCX chunks have no page number and stay separate."""
    by_page: dict = defaultdict(list)
    order = []
    for c in sorted(chunks, key=lambda c: (c.get("page_number") or 0, c.get("chunk_index") or 0)):
        key = c.get("page_number") if isinstance(c.get("page_number"), int) else ("chunk", c.get("chunk_index"))
        if key not in by_page:
            order.append(key)
        by_page[key].append(" ".join((c.get("text") or "").split()))
    for key in order:
        yield (key if isinstance(key, int) else None), " ".join(by_page[key])


def _anchors(text: str):
    """Printed headers that identify a paper: a catalogue subject or a course code next to 'Subject:'."""
    out = []
    for m in SUBJECT_HEADER.finditer(text):
        lo = max(0, m.start() - 400)
        window = text[lo:m.end() + 300]
        subject = match_header(m.group(1))
        code = read_course_code(text[max(0, m.start() - 160):m.end() + 260])
        if subject or code:
            out.append((m.start(), subject, m.group(1).strip(), header_fields(window, m.start() - lo)))
    for m in re.finditer(r"(?i)\bcode\s*(?:no\.?)?\s*[:;]?\s*", text):
        code = read_course_code(text[m.end():m.end() + 16])
        if code and not any(abs(pos - m.start()) < 400 for pos, *_ in out):
            lo = max(0, m.start() - 300)
            out.append((m.start(), None, None, header_fields(text[lo:m.end() + 300], m.start() - lo)))
    # Weak boundary: an exam title with no readable "Subject:" line nearby. It starts a new paper of unknown
    # subject (after body text), so a header-less paper never inherits the previous paper's subject.
    for m in EXAM_TITLE.finditer(text):
        if not any(-450 < pos - m.start() < 450 for pos, *_ in out):
            lo = max(0, m.start() - 200)
            out.append((m.start(), None, None, header_fields(text[lo:m.end() + 300], m.start() - lo)))
    return sorted(out, key=lambda a: a[0])


EXAM_TITLE = re.compile(r"(?i)\b(?:mid|end)[\s-]*(?:sem(?:ester)?|term)\s+(?:theory\s+)?exam(?:ination)?\b")


def _differs(a, b) -> bool:
    return a is not None and b is not None and a != b


def _new_paper(doc: dict, seq: int) -> Paper:
    path = doc["source_path"]
    p = Paper(id=f"{doc['file_id']}#{seq}", first_year=first_year_folder(path))
    p.sources = [{"file_id": doc["file_id"], "file_name": doc["file_name"], "folder": doc["folder"], "pages": set()}]
    return p


def _apply_header(p: Paper, subject, raw, fields):
    if subject and not p.subject:
        p.subject, p.subject_header, p.subject_source = subject.name, raw, "header"
    if fields["course_code"] and not p.course_code:
        p.course_code = fields["course_code"]
    if fields["exam_type"] and not p.exam_type:
        p.exam_type, p.exam_type_source = fields["exam_type"], "header"
    if fields["session"] and not p.term:
        p.term, p.session_label, p.session_source = fields["session"]["term"], fields["session"]["label"], "header"
    if fields["semester"] and not p.semester:
        p.semester, p.semester_source = fields["semester"], "header"
    if fields["branches"] and not p.branches:
        p.branches, p.branch_source = set(fields["branches"]), "header"
    if fields["academic_year"] and not p.academic_year:
        p.academic_year = fields["academic_year"]


BODY_BEFORE_NEW_HEADER = 600


def _reconstruct(doc: dict, chunks: list[dict]) -> list[Paper]:
    """Split a file into papers at printed headers. A header starts a new paper when its fields differ from
    the current paper's, or when the current paper already has question text since its own header (an exam
    paper prints its header once, so a later header is the next paper even if the fields look the same or
    are unreadable). Otherwise the header continues the current paper."""
    papers: list[Paper] = []
    current: Optional[Paper] = None
    body = 0                                   # characters of the current paper since its header
    for page, text in _pages(chunks):
        start = 0
        for pos, subject, raw, fields in _anchors(text):
            seen = body + (pos - start)
            starts_new = current is None or seen > BODY_BEFORE_NEW_HEADER or (
                _differs(subject.name if subject else None, current.subject)
                or _differs(fields["course_code"], current.course_code)
                or _differs(fields["session"]["term"] if fields["session"] else None, current.term)
                or _differs(fields["exam_type"], current.exam_type))
            if starts_new:
                if current is not None:
                    current.segments.append((page, text[start:pos]))
                    current.sources[0]["pages"].add(page)
                current = _new_paper(doc, len(papers))
                papers.append(current)
                start, body = pos, 0
            else:
                body = seen
                current.segments.append((page, text[start:pos]))
                start = pos
            _apply_header(current, subject, raw, fields)
        if current is None:
            current = _new_paper(doc, len(papers))
            papers.append(current)
        current.segments.append((page, text[start:]))
        current.sources[0]["pages"].add(page)
        body += len(text) - start
    return papers


def _fill_missing(doc: dict, papers: list[Paper], code_map: dict):
    path = doc["source_path"]
    doc_terms = {(p.term, p.session_label) for p in papers if p.term}
    name_subject = subject_from_name(path)
    name_session = session_from_name(path)
    f_sem = folder_semester(path)
    f_branch = folder_branch(path)
    name_exam = read_exam_type(path)
    headed = [p for p in papers if p.subject]
    for p in papers:
        if not p.subject and p.course_code and p.course_code in code_map:
            p.subject, p.subject_source = code_map[p.course_code], "course code"
        if not p.subject and name_subject and len(headed) <= 1:
            p.subject, p.subject_source = name_subject.name, "file or folder name"
        # A compilation's one readable session says nothing about its other papers: single-paper files only.
        if not p.term and len(doc_terms) == 1 and len(papers) == 1:
            p.term, p.session_label = next(iter(doc_terms))
            p.session_source = "document (single session)"
        if not p.term and name_session:
            p.term, p.session_label, p.session_source = name_session["term"], name_session["label"], "file name"
        if not p.term and p.academic_year and p.semester:
            start = int(p.academic_year[:4])
            p.term = f"Autumn {start}" if p.semester % 2 else f"Spring {start + 1}"
            p.session_source = "academic year + semester parity (inferred)"
        if not p.exam_type and name_exam:
            p.exam_type, p.exam_type_source = name_exam, "file or folder name"
        # The folder semester is reliable; an OCR'd header semester is not (a first-year paper read as
        # "VII semester"). First-year papers can only be semester 1 or 2.
        if f_sem:
            p.semester, p.semester_source = f_sem, "folder"
        elif p.first_year and p.semester not in (None, 1, 2):
            p.semester, p.semester_source = None, None
        if not p.branches and f_branch:
            p.branches, p.branch_source = {f_branch}, "folder"


def _extract_questions(p: Paper):
    seen = set()
    src = p.sources[0]
    for page, text in p.segments:
        for i, unit in enumerate(split_questions(text)):
            norm = normalize(unit["text"])
            if norm in seen:                       # chunk overlap or repeated page text
                continue
            seen.add(norm)
            p.questions.append(Question(
                id=f"{p.id}:{len(p.questions)}", paper_id=p.id, file_id=src["file_id"], file_name=src["file_name"],
                folder=src["folder"], page=page, number=unit["number"], text=unit["text"], norm=norm,
                masked=masked(norm), content=frozenset(content_words(unit["text"])), uncertain=unit["uncertain"]))
    p.segments = []


class _DSU:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def _compatible(a: Paper, b: Paper) -> bool:
    return not (_differs(a.subject, b.subject) or _differs(a.term, b.term) or _differs(a.exam_type, b.exam_type)
                or _differs(a.course_code, b.course_code))


def _merge_copies(papers: list[Paper]) -> list[Paper]:
    dsu = _DSU()
    norms = {p.id: {q.norm for q in p.questions if len(q.norm.split()) >= MIN_WORDS} for p in papers}
    by_key = defaultdict(list)
    for p in papers:
        if p.subject and p.term:
            by_key[(p.subject, p.term, p.exam_type)].append(p)
    for group in by_key.values():
        for a, b in combinations(group, 2):
            shared = len(norms[a.id] & norms[b.id])
            same_code = a.course_code is not None and a.course_code == b.course_code
            # Same subject, session, exam type and printed course code is one examination even when OCR and
            # DOCX wording differ; without a shared code, require shared questions.
            if _compatible(a, b) and (same_code or shared >= 2 or min(len(norms[a.id]), len(norms[b.id])) < 3):
                dsu.union(a.id, b.id)
    holders = defaultdict(set)
    for p in papers:
        for n in norms[p.id]:
            holders[n].add(p.id)
    pair_shared = defaultdict(int)
    for ids in holders.values():
        if 1 < len(ids) <= 12:
            for a, b in combinations(sorted(ids), 2):
                pair_shared[(a, b)] += 1
    by_id = {p.id: p for p in papers}
    for (a, b), n in pair_shared.items():
        small = min(len(norms[a]), len(norms[b]))
        pa, pb = by_id[a], by_id[b]
        # Mostly identical question sets are one paper even when OCR misread the exam type in one copy;
        # a different subject, session or course code still keeps them apart.
        same_paper = n >= 3 and n >= 0.6 * small and not (
            _differs(pa.subject, pb.subject) or _differs(pa.term, pb.term) or _differs(pa.course_code, pb.course_code))
        if same_paper or (n >= 3 and n >= 0.5 * small and _compatible(pa, pb)):
            dsu.union(a, b)
    groups = defaultdict(list)
    for p in papers:
        groups[dsu.find(p.id)].append(p)
    merged = []
    for members in groups.values():
        members.sort(key=lambda p: (-len(p.questions), p.id))
        base = members[0]
        for other in members[1:]:
            for attr in ("subject", "subject_header", "subject_source", "course_code", "exam_type",
                         "exam_type_source", "term", "session_label", "session_source", "academic_year",
                         "semester", "semester_source", "branch_source"):
                if getattr(base, attr) is None and getattr(other, attr) is not None:
                    setattr(base, attr, getattr(other, attr))
            base.branches |= other.branches
            base.first_year = base.first_year or other.first_year
            base.sources.extend(other.sources)
            known = {q.norm for q in base.questions}
            for q in other.questions:
                if q.norm not in known:
                    known.add(q.norm)
                    q.paper_id = base.id
                    base.questions.append(q)
            base.copies_merged += 1
        merged.append(base)
    return merged


def _eligible(q: Question) -> bool:
    return not q.uncertain and len(q.norm.split()) >= MIN_WORDS and len(q.content) >= MIN_CONTENT


def _shared_questions(a: Paper, b: Paper) -> int:
    na = {q.norm for q in a.questions if len(q.norm.split()) >= MIN_WORDS}
    return len(na & {q.norm for q in b.questions if len(q.norm.split()) >= MIN_WORDS})


def _occasions(items: list[tuple[Question, Paper]]):
    """Distinct known examinations: one per term; two when a known mid-sem and a known end-sem paper of that
    term both hold the question AND the two papers share at most 2 questions (more means one paper was
    split or copied with a misread exam type, not a genuine mid -> end repeat)."""
    terms = defaultdict(dict)
    for _, p in items:
        if p.term:
            terms[p.term].setdefault(p.exam_type, p)
    out = []
    for term, by_exam in terms.items():
        mid, end = by_exam.get("mid"), by_exam.get("end")
        if mid and end and _shared_questions(mid, end) <= 2:
            out.extend([(term, "end"), (term, "mid")])
        else:
            out.append((term, None))
    return sorted(out, key=lambda o: _term_sort(o[0]))


def _repeats(index: Index):
    by_subject = defaultdict(list)
    for p in index.papers.values():
        if not p.subject:
            continue
        for q in p.questions:
            if _eligible(q):
                by_subject[p.subject].append((q, p))
    exact, changed, near = [], [], []
    excluded_unknown = 0
    for subject, items in by_subject.items():
        excluded_unknown += sum(1 for _, p in items if not p.term)
        dated = [(q, p) for q, p in items if p.term]
        groups = defaultdict(list)
        for q, p in dated:
            groups[q.norm].append((q, p))
        exact_norms = set()
        for norm, its in groups.items():
            occ = _occasions(its)
            if len({p.id for _, p in its}) >= 2 and len(occ) >= 2:
                exact_norms.add(norm)
                exact.append({"subject": subject, "text": its[0][0].text, "occasions": occ,
                              "citations": [_citation(q, p) for q, p in its]})
        mgroups = defaultdict(list)
        for q, p in dated:
            mgroups[q.masked].append((q, p))
        changed_masks = set()
        for mask, its in mgroups.items():
            if "#" not in mask or len({q.norm for q, _ in its}) < 2:
                continue
            occ = _occasions(its)
            if len({p.id for _, p in its}) >= 2 and len(occ) >= 2:
                changed_masks.add(mask)
                changed.append({"subject": subject, "texts": sorted({q.text for q, _ in its})[:4], "occasions": occ,
                                "citations": [_citation(q, p) for q, p in its]})
        uniq = {}
        for q, p in dated:
            uniq.setdefault(q.norm, (q, p))
        cands = list(uniq.values())
        for (qa, pa), (qb, pb) in combinations(cands, 2):
            shared = qa.content & qb.content
            if len(shared) < MIN_CONTENT:
                continue
            j = len(shared) / len(qa.content | qb.content)
            if j < NEAR_JACCARD:
                continue
            if pa.id == pb.id or qa.masked == qb.masked or (qa.norm in exact_norms and qb.norm in exact_norms):
                continue
            if len(_occasions([(qa, pa), (qb, pb)])) < 2:
                continue
            r = difflib.SequenceMatcher(None, " ".join(sorted(qa.content)), " ".join(sorted(qb.content))).ratio()
            ratio = difflib.SequenceMatcher(None, qa.norm, qb.norm).ratio()
            if r >= NEAR_RATIO and ratio >= NEAR_RATIO:
                near.append({"subject": subject, "similarity": round(min(j, ratio), 2),
                             "a": {"text": qa.text, **_citation(qa, pa)}, "b": {"text": qb.text, **_citation(qb, pb)}})
    key = lambda r: (-len(r["occasions"]), r["subject"])
    index.exact = sorted(exact, key=key)
    index.changed = sorted(changed, key=key)
    index.near = sorted(near, key=lambda r: (-r["similarity"], r["subject"]))
    index.stats["questions_excluded_unknown_session"] = excluded_unknown


EXAMPLE_VISIBLE_CHARS = 120
_PHRASE_STOP = {"following", "given", "suitable", "example", "neat", "diagram", "differentiate", "between"}


def _topics(index: Index):
    for p in index.papers.values():
        if not p.subject or not is_curated(p.subject):
            continue
        for label, rx in topic_patterns(p.subject):
            matches = [(q, rx.search(q.text).start()) for q in p.questions if rx.search(q.text)]
            if matches:
                # Best example: a cleanly extracted question whose topic words are in the visible opening
                # (an OCR merge that mentions "queue" only at the end is a poor example of Queues).
                matches.sort(key=lambda qm: (qm[0].uncertain, qm[1] > EXAMPLE_VISIBLE_CHARS, qm[1]))
                p.topics[label] = matches[0][0]
    by_subject = defaultdict(lambda: defaultdict(set))
    for p in index.papers.values():
        if p.subject and not is_curated(p.subject):
            for q in p.questions:
                w = [x for x in content_words(q.text) if x not in _PHRASE_STOP]
                for i in range(len(w) - 1):
                    by_subject[p.subject][f"{w[i]} {w[i + 1]}"].add(p.id)
    for subject, phrases in by_subject.items():
        top = sorted(((ph, len(ids)) for ph, ids in phrases.items() if len(ids) >= 3), key=lambda x: (-x[1], x[0]))
        index.auto_phrases[subject] = top[:10]


def build_index(documents: list[dict], chunks: list[dict], fingerprint: str = "") -> Index:
    started = time.time()
    index = Index()
    index.fingerprint = fingerprint
    approved = {d["file_id"]: d for d in documents if d.get("approved")}
    by_file = defaultdict(list)
    for c in chunks:
        if c.get("approved") and c.get("file_id") in approved:      # defence in depth: approved only
            by_file[c["file_id"]].append(c)
    raw: list[tuple[dict, list[Paper]]] = []
    for fid, d in approved.items():
        doc = {"file_id": fid, "file_name": d.get("file_name") or "", "source_path": d.get("source_path") or "",
               "folder": "/".join((d.get("source_path") or "").split("/")[:-1])}
        index.documents[fid] = doc
        raw.append((doc, _reconstruct(doc, by_file.get(fid, []))))
    code_votes = defaultdict(lambda: defaultdict(int))
    for _, papers in raw:
        for p in papers:
            if p.subject and p.course_code and p.subject_source == "header":
                code_votes[p.course_code][p.subject] += 1
    code_map = {code: max(v, key=v.get) for code, v in code_votes.items() if len(v) == 1}
    all_papers = []
    for doc, papers in raw:
        _fill_missing(doc, papers, code_map)
        for p in papers:
            _extract_questions(p)
        kept = [p for p in papers if p.questions or (p.subject and len(papers) == 1)]
        if not any(p.questions for p in papers):
            index.docs_without_questions.append({"file_name": doc["file_name"], "folder": doc["folder"]})
        all_papers.extend(kept)
    for p in _merge_copies(all_papers):
        index.papers[p.id] = p
    _repeats(index)
    _topics(index)
    qs = [q for p in index.papers.values() for q in p.questions]
    index.stats.update({
        "approved_documents": len(approved),
        "documents_with_questions": len(approved) - len(index.docs_without_questions),
        "documents_without_questions": len(index.docs_without_questions),
        "papers": len(index.papers),
        "papers_with_subject": sum(1 for p in index.papers.values() if p.subject),
        "papers_with_known_session": sum(1 for p in index.papers.values() if p.term),
        "papers_without_page_numbers": sum(1 for p in index.papers.values()
                                           if all(q.page is None for q in p.questions) and p.questions),
        "copies_merged": sum(p.copies_merged for p in index.papers.values()),
        "questions": len(qs),
        "questions_uncertain": sum(1 for q in qs if q.uncertain),
        "questions_unknown_session": sum(1 for q in qs if not index.papers[q.paper_id].term),
        "sessions": sorted({p.term for p in index.papers.values() if p.term}, key=_term_sort),
        "subjects": len({p.subject for p in index.papers.values() if p.subject}),
        "course_codes_mapped": len(code_map),
        "exact_repeats": len(index.exact), "changed_value_repeats": len(index.changed),
        "possible_near_repeats": len(index.near),
    })
    index.build_seconds = round(time.time() - started, 2)
    return index


# ------------------------------------------------------------------------------------------------------
DOC_PROJECTION = {"_id": 0, "file_id": 1, "file_name": 1, "source_path": 1, "approved": 1, "updated_at": 1}
CHUNK_PROJECTION = {"_id": 0, "file_id": 1, "page_number": 1, "chunk_index": 1, "text": 1, "approved": 1}


def fingerprint_of(rows: list[dict]) -> str:
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda r: r["file_id"]):
        h.update(f"{r['file_id']}|{r.get('updated_at')}\n".encode())
    return h.hexdigest()


class AnalyticsWarmingUp(Exception):
    """The index is being built and was not ready within the caller's wait budget."""

    def __init__(self, retry_after: int):
        super().__init__(f"PYQ analytics index is being built; retry in {retry_after}s")
        self.retry_after = retry_after


class AnalyticsUnavailable(Exception):
    """The last index build failed; another build is attempted on a later request."""


# The first MongoDB operation of a fresh process can exceed the 8 s server-selection limit (observed locally:
# the analytics index's first read failed with ServerSelectionTimeoutError, /search worked 2 s later).
# These errors are retried inside the background build instead of failing the student's request.
TRANSIENT_DB_ERRORS = (ServerSelectionTimeoutError, AutoReconnect, NetworkTimeout)
BUILD_RETRY_DELAYS_S = (3, 8)
FAILED_BUILD_RETRY_S = 15
DEFAULT_RETRY_AFTER_S = 20


class AnalyticsCache:
    """One index per process, built in a background thread so no request ever runs the build itself.

    `loader(db)` -> (documents, chunks); `fingerprinter(db)` -> str. `get(db, wait_s)` returns the current
    index, or waits up to `wait_s` for an in-progress build and then raises AnalyticsWarmingUp. An index
    built from data older than the latest invalidate() (approval change) is never returned."""

    def __init__(self, check_interval_s: int = CHECK_INTERVAL_S,
                 loader: Optional[Callable] = None, fingerprinter: Optional[Callable] = None,
                 retry_delays_s: tuple = BUILD_RETRY_DELAYS_S):
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._done.set()
        self._index: Optional[Index] = None
        self._checked_at = 0.0
        self._generation = 0              # bumped by invalidate() and by a changed fingerprint
        self._built_generation = -1       # generation the current index was built for
        self._building = False
        self._build_started = 0.0
        self._error: Optional[BaseException] = None
        self._error_at = 0.0
        self.check_interval_s = check_interval_s
        self.retry_delays_s = retry_delays_s
        self.loader = loader or self._load
        self.fingerprinter = fingerprinter or self._fingerprint
        self.builds = 0

    @staticmethod
    def _fingerprint(db) -> str:
        from app.vectorstore.mongo_client import DOCUMENTS
        return fingerprint_of(list(db[DOCUMENTS].find({"approved": True}, {"_id": 0, "file_id": 1, "updated_at": 1})))

    @staticmethod
    def _load(db):
        from app.vectorstore.mongo_client import CHUNKS, DOCUMENTS
        docs = list(db[DOCUMENTS].find({"approved": True, "status": "indexed"}, DOC_PROJECTION).batch_size(200))
        chunks = list(db[CHUNKS].find({"approved": True}, CHUNK_PROJECTION).batch_size(200))
        return docs, chunks

    def invalidate(self):
        with self._lock:
            self._generation += 1

    def peek(self) -> Optional[Index]:
        """The current index if it is up to date, else None. Never waits, builds or touches MongoDB, so a
        search can use it opportunistically (an index built before the latest approval change is not
        returned)."""
        with self._lock:
            if self._index is not None and self._built_generation == self._generation:
                return self._index
        return None

    def status(self) -> dict:
        with self._lock:
            return {"ready": self._index is not None and self._built_generation == self._generation,
                    "building": self._building, "builds": self.builds,
                    "last_error": type(self._error).__name__ if self._error else None}

    def start_build(self, db=None, db_factory: Optional[Callable] = None) -> bool:
        """Start a background build unless one is already running. Returns True if a build was started."""
        with self._lock:
            if self._building:
                return False
            self._building = True
            self._done.clear()
            self._build_started = time.time()
            generation = self._generation
        threading.Thread(target=self._build, args=(db, db_factory, generation), daemon=True,
                         name="pyq-analytics-build").start()
        return True

    def _build(self, db, db_factory, generation):
        index, error = None, None
        try:
            if db_factory is not None:
                db = db_factory()
            for attempt, delay in enumerate((*self.retry_delays_s, None), start=1):
                try:
                    fp = self.fingerprinter(db)
                    docs, chunks = self.loader(db)
                    index = build_index(docs, chunks, fingerprint=fp)
                    error = None
                    break
                except TRANSIENT_DB_ERRORS as exc:
                    error = exc
                    log.warning("PYQ analytics build attempt %s failed (%s)%s", attempt, type(exc).__name__,
                                f"; retrying in {delay}s" if delay is not None else "; giving up")
                    if delay is None:
                        break
                    time.sleep(delay)
        except Exception as exc:  # noqa: BLE001 - reported as unavailable, never leaked to clients
            error = exc
            log.error("PYQ analytics build failed (%s)", type(exc).__name__)
        finally:
            with self._lock:
                if index is not None:
                    self._index = index
                    self._built_generation = generation
                    self._checked_at = time.time()
                    self._error = None
                    self.builds += 1
                else:
                    self._error = error or RuntimeError("build failed")
                    self._error_at = time.time()
                self._building = False
                # Inside the lock: a build started right after this one must not find its event already set
                # (waiters would then spin until it finished).
                self._done.set()
            if index is not None:
                log.info("PYQ analytics index built: %s papers, %s questions in %ss",
                         index.stats["papers"], index.stats["questions"], index.build_seconds)

    def _retry_after(self) -> int:
        with self._lock:
            previous = self._index.build_seconds if self._index else None
            elapsed = time.time() - self._build_started if self._building else 0
        if previous:
            return max(5, min(60, int(previous * 2 - elapsed) + 5))
        return DEFAULT_RETRY_AFTER_S

    def get(self, db, wait_s: Optional[float] = None) -> Index:
        """Current index, waiting at most `wait_s` seconds (None = until done) for a background build."""
        deadline = None if wait_s is None else time.time() + wait_s
        while True:
            with self._lock:
                index = self._index
                current = index is not None and self._built_generation == self._generation
                recently_checked = time.time() - self._checked_at < self.check_interval_s
                building = self._building
                recent_error = (self._error is not None and not building
                                and time.time() - self._error_at < FAILED_BUILD_RETRY_S)
            if current and recently_checked:
                return index
            if current and not building:
                try:                                   # cheap periodic check for new/removed approvals
                    fp = self.fingerprinter(db)
                except TRANSIENT_DB_ERRORS:
                    return index                       # transient blip: the index is still the latest known
                if fp == index.fingerprint:
                    with self._lock:
                        self._checked_at = time.time()
                    return index
                with self._lock:
                    # Data changed: never serve the old index. Bump once, even if several requests saw it.
                    if self._index is index and self._built_generation == self._generation:
                        self._generation += 1
                continue
            if recent_error:
                raise AnalyticsUnavailable(type(self._error).__name__)
            self.start_build(db)
            remaining = None if deadline is None else max(0.0, deadline - time.time())
            if not self._done.wait(timeout=remaining):
                raise AnalyticsWarmingUp(self._retry_after())
            with self._lock:
                failed = self._error is not None and not self._building
            if failed:
                raise AnalyticsUnavailable(type(self._error).__name__)
            # Built, but for an older generation (approval changed meanwhile): loop and build again.
            if deadline is not None and time.time() >= deadline:
                raise AnalyticsWarmingUp(self._retry_after())


cache = AnalyticsCache()
