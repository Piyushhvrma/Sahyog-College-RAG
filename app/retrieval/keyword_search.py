"""Keyword search: Atlas Search ($search) when its index exists, else a standard $text index."""
import logging
import math
import re
from typing import Any

from pymongo.database import Database
from pymongo.errors import OperationFailure

from app.vectorstore.index_manager import TEXT_INDEX_NAME
from app.vectorstore.mongo_client import CHUNKS

log = logging.getLogger(__name__)

SEARCH_FIELDS = ["text", "file_name", "document_name", "heading", "subject"]

# Conversational filler (English + Hinglish). Atlas Search uses matchCriteria "all" for
# precision, so a word like "batao" that never appears in a document would otherwise make
# "Data Structures ke important topics batao" return zero hits.
FILLER_TERMS = frozenset({
    # Hinglish
    "ke", "ki", "ka", "ko", "se", "mein", "mai", "hai", "hain", "ho", "kya", "kaun",
    "kaunse", "konse", "kon", "batao", "bata", "btao", "bataiye", "bataye", "bataao",
    "samjhao", "samjha", "samjhaiye", "chahiye", "chaiye", "dedo", "de", "dijiye", "do",
    "karo", "kar", "kr", "aur", "bhi", "wala", "wale", "wali", "ye", "yeh", "woh", "vo",
    "mujhe", "muje", "hume", "humko", "zara", "thoda", "sab", "saare", "sare",
    "kitni", "kitna", "kitne", "kab", "kahan", "baare", "bare", "kehte", "kehta", "kehti",
    "likha", "hota", "hoti", "hote", "diya", "gaya",
    # Words about the notes themselves, which the note text rarely contains
    "notes", "note", "covered", "cover", "mentioned",
    # English
    "please", "pls", "plz", "tell", "about", "what", "which", "are", "is", "the", "an",
    "of", "for", "give", "show", "list", "explain", "important", "imp", "topic", "topics",
    "some", "all", "can", "could", "you", "need", "want", "on", "in", "to", "and", "my", "us",
    # "any other subject PYQs" matched exam instructions ("attempt any ... other") on these words
    "any", "other", "another",
}) | frozenset({
    # Words describing the corpus itself. Every approved document is a previous-year paper,
    # so "PYQ", "question paper" or "end sem" never separate one document from another, but
    # with matchCriteria "all" they made such queries return nothing (the rewriter even expands
    # "pyq" to "previous year question paper"), and in the relaxed pass they let unrelated
    # papers match on generic words. Branch, semester, year and exam type still rank results
    # through the metadata hints parsed from the original question.
    "pyq", "pyqs", "pyp", "pyps", "previous", "prev", "year", "years", "yr", "question",
    "questions", "ques", "paper", "papers", "qp", "qps", "exam", "exams", "examination",
    "examinations", "sem", "semester", "semesters", "mid", "end", "midsem", "endsem",
    "midterm", "mse", "ese", "1st", "2nd", "3rd", "4th", "5th", "6th", "7th", "8th",
    "branch", "subject", "subjects", "college", "nit", "nitrr", "raipur", "uploaded",
    "upload", "document", "documents", "pdf", "pdfs", "file", "files", "asked", "came",
    "repeated", "frequently", "most",
    # Branch abbreviations (ranked through the branch hint; chunk text spells branches out)
    "cse", "ece", "eee", "ee", "it", "me", "ce", "mme", "che", "bt", "bme",
    # Question verbs present in almost every paper
    "define", "write", "describe", "discuss", "derive", "prove", "how", "why", "when",
    "where", "who", "briefly",
    # Hinglish phrasing about past papers
    "pichle", "pichla", "pichhle", "saal", "purane", "purana", "purani", "aaye", "aaya",
    "aye", "puche", "pucha", "poocha", "sawal", "sawaal", "dikhao", "kuch", "koi", "liye",
    # Phrasing about what a document says
    "say", "says", "contain", "contains", "regarding",
})
# Subject abbreviations students type but papers spell out ("DBMS" occurs in no chunk; papers say
# "Database Management System"). The Atlas index has no stemming, so each expansion uses the form
# found in the corpus, or a word shared by singular and plural ("operating" for OS). Ambiguous
# abbreviations (AI/ML, DE/SE, CS, FM, EM) are deliberately not expanded.
SUBJECT_ABBREVIATIONS = {
    "dbms": "database management", "rdbms": "database management",
    "os": "operating", "cn": "computer networks", "ds": "data structure",
    "oop": "object oriented", "oops": "object oriented", "oopm": "object oriented",
    "toc": "theory computation", "coa": "computer organization", "md": "machine design",
    "hmt": "heat transfer", "som": "strength materials", "rac": "refrigeration",
    "bee": "basic electrical", "ps": "power system",
}
# "first year", "5th sem", "last year", "final semester": the period is a hint, not content.
# Removed as a phrase so "Maths II" or "second law" keep their numbers.
_PERIOD_PHRASE = re.compile(
    r"\b(?:[1-8](?:st|nd|rd|th)|first|second|third|fourth|fifth|sixth|seventh|eighth|final|last)"
    r"\s+(?:year|yr|sem|semester)s?\b",
    re.I,
)


def keyword_query(query: str) -> str:
    """Drop conversational filler and corpus-generic words so all-terms matching keys on
    subject/content words.

    Returns the original query if nothing meaningful would remain."""
    terms = re.findall(r"[\w]+", _PERIOD_PHRASE.sub(" ", query), flags=re.UNICODE)
    kept: list[str] = []
    for term in terms:
        folded = term.casefold()
        if folded in SUBJECT_ABBREVIATIONS:
            kept.extend(SUBJECT_ABBREVIATIONS[folded].split())
        elif folded not in FILLER_TERMS:
            kept.append(term)
    return " ".join(kept) if kept else query


def _normalized_phrase(value: str) -> str:
    return " ".join(re.findall(r"[\w]+", value.casefold(), flags=re.UNICODE))


def _text_search_phrase(query: str) -> str:
    terms = re.findall(r"[\w]+", query, flags=re.UNICODE)
    phrase = " ".join(terms)
    if len(terms) > 1:
        return f'"{phrase}"'
    return phrase or query


def _atlas_search(db: Database, query: str, limit: int, filters: dict[str, Any],
                  index_name: str = TEXT_INDEX_NAME) -> list[dict]:
    pipeline: list[dict] = [
        {"$search": {
            "index": index_name,
            "compound": {
                "must": [{
                    "text": {
                        "query": query,
                        "path": SEARCH_FIELDS,
                        "matchCriteria": "all",
                        "score": {"boost": {"value": 1}},
                    }
                }],
                "should": [
                    {
                        "phrase": {
                            "query": query,
                            "path": "file_name",
                            "score": {"boost": {"value": 20}},
                        }
                    },
                    {
                        "phrase": {
                            "query": query,
                            "path": "document_name",
                            "score": {"boost": {"value": 16}},
                        }
                    },
                    {
                        "phrase": {
                            "query": query,
                            "path": "text",
                            "score": {"boost": {"value": 5}},
                        }
                    },
                    {
                        "phrase": {
                            "query": query,
                            "path": "heading",
                            "score": {"boost": {"value": 4}},
                        }
                    },
                ],
                "filter": [{"equals": {"path": "approved", "value": True}}],
            },
        }},
        {"$limit": limit * 3},
        {"$addFields": {"_kscore": {"$meta": "searchScore"}}},
    ]
    post = {k: v for k, v in filters.items() if k != "approved"}
    if post:
        pipeline.append({"$match": post})
    pipeline += [{"$limit": limit}, {"$project": {"embedding": 0}}]
    return list(db[CHUNKS].aggregate(pipeline))


RELAXED_MIN_TERMS = 3


def relaxed_minimum_match(term_count: int) -> int:
    """Terms a chunk must contain in the relaxed pass: two thirds, rounded up (at least 2)."""
    return max(2, math.ceil(term_count * 2 / 3))


def _atlas_search_relaxed(db: Database, query: str, limit: int, filters: dict[str, Any],
                          index_name: str = TEXT_INDEX_NAME) -> list[dict]:
    """Second pass for longer questions when the all-terms query finds nothing.

    "Explain the Orsat Gas Analyzer experiment procedure in Applied Chemistry" keeps the word
    "procedure", which no matching chunk contains, so the strict pass returns zero.
    Here each term is its own clause and a chunk must match two thirds of them; chunks that
    match more terms score higher. Short queries (1-2 terms) never relax, which keeps the
    "Data Structures" vs chemistry "structures" precision of the strict pass."""
    terms = list(dict.fromkeys(
        term.casefold() for term in re.findall(r"[\w]+", query, flags=re.UNICODE)
    ))
    if len(terms) < RELAXED_MIN_TERMS:
        return []
    pipeline: list[dict] = [
        {"$search": {
            "index": index_name,
            "compound": {
                "should": [
                    {"text": {"query": term, "path": SEARCH_FIELDS}} for term in terms
                ],
                "minimumShouldMatch": relaxed_minimum_match(len(terms)),
                "filter": [{"equals": {"path": "approved", "value": True}}],
            },
        }},
        {"$limit": limit * 3},
        {"$addFields": {"_kscore": {"$meta": "searchScore"}}},
    ]
    post = {k: v for k, v in filters.items() if k != "approved"}
    if post:
        pipeline.append({"$match": post})
    pipeline += [{"$limit": limit}, {"$project": {"embedding": 0}}]
    return list(db[CHUNKS].aggregate(pipeline))


def _text_fallback(db: Database, query: str, limit: int, filters: dict[str, Any]) -> list[dict]:
    q = {"$text": {"$search": _text_search_phrase(query)}, **filters}
    cur = (db[CHUNKS].find(q, {"embedding": 0, "_kscore": {"$meta": "textScore"}})
           .sort([("_kscore", {"$meta": "textScore"})]).limit(limit))
    results = list(cur)
    phrase = _normalized_phrase(query)
    if phrase:
        results.sort(
            key=lambda result: phrase in _normalized_phrase(
                result.get("file_name") or result.get("document_name") or ""
            ),
            reverse=True,
        )
    return results


def keyword_search(db: Database, query: str, limit: int = 20,
                   filters: dict[str, Any] | None = None,
                   index_name: str = TEXT_INDEX_NAME) -> tuple[list[dict], str]:
    """Returns (results, engine_used)."""
    filters = dict(filters or {})
    filters["approved"] = True
    query = keyword_query(query)
    atlas_failed = False
    try:
        atlas_results = _atlas_search(db, query, limit, filters, index_name=index_name)
    except OperationFailure as exc:
        atlas_failed = True
        log.warning(
            "Atlas Search failed (%s); trying the approved-only MongoDB text index.",
            type(exc).__name__,
        )
    else:
        if atlas_results:
            return atlas_results, "atlas_search"
        try:
            relaxed_results = _atlas_search_relaxed(
                db, query, limit, filters, index_name=index_name
            )
        except OperationFailure as exc:
            relaxed_results = []
            log.warning("Relaxed Atlas Search failed (%s).", type(exc).__name__)
        if relaxed_results:
            return relaxed_results, "atlas_search_relaxed"
        log.info(
            "Atlas Search returned zero hits; trying the approved-only MongoDB text index."
        )

    try:
        text_results = _text_fallback(db, query, limit, filters)
    except OperationFailure as exc:
        log.error(
            "MongoDB text fallback failed (%s); verify the text_fallback index.",
            type(exc).__name__,
        )
        raise

    if atlas_failed:
        log.warning("MongoDB text fallback returned %d hits.", len(text_results))
    elif text_results:
        log.warning(
            "Atlas Search returned zero hits but MongoDB text fallback found %d; "
            "the Atlas Search index may be stale or missing field mappings.",
            len(text_results),
        )
    else:
        log.info("Both Atlas Search and MongoDB text fallback returned zero hits.")
    return text_results, "text_index"
