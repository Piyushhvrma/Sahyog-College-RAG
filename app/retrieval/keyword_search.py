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
    # Words that describe the request rather than the content ("Compare all available Computer
    # Programming mid-semester papers and identify repeated topics" matched nothing on all terms).
    "compare", "comparison", "available", "identify", "related", "relating", "appeared", "appear",
    "appears", "multiple", "across", "recurring", "repeat", "repeats", "practice", "generate", "me",
    "give", "find", "every", "each", "both", "similar",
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


# The Atlas index uses lucene.standard (no stemming), so "linked lists" never matched "linked list".
# Each query term is searched together with its singular/plural form instead. Variants are only ever
# OR-ed with the original word, so they can add matches but never remove one.
IRREGULAR_PLURALS = {
    "matrix": "matrices", "index": "indices", "vertex": "vertices", "analysis": "analyses",
    "axis": "axes", "criterion": "criteria", "phenomenon": "phenomena", "basis": "bases",
    "hypothesis": "hypotheses", "thesis": "theses",
}
_IRREGULAR_SINGULARS = {v: k for k, v in IRREGULAR_PLURALS.items()}
# Words whose final "s" is not a plural ("physics", "thermodynamics", "process", "gas").
_NOT_PLURAL = re.compile(r"(?:ics|ss|us|is|ous|ys|ws|data|series|species|news|means|gas|bias|alias|atlas)$")
MAX_QUERY_TERMS = 32
# Function words never get a variant ("from" -> "froms" only adds a clause that cannot match).
_NO_VARIANT = frozenset("""from with into onto than then this that these those their there where when while
what which without within about above below between under over other only also such same given using used
following none some many much more most very""".split())


def term_variants(term: str) -> list[str]:
    """[term] plus its regular/irregular singular or plural (lower case), original first."""
    t = term.casefold()
    variants = [t]
    if not t.isalpha() or len(t) < 4 or t in _NO_VARIANT or t.endswith("ly"):
        return variants
    if t in IRREGULAR_PLURALS:
        variants.append(IRREGULAR_PLURALS[t])
    elif t in _IRREGULAR_SINGULARS:
        variants.append(_IRREGULAR_SINGULARS[t])
    elif t.endswith("ies") and len(t) > 4:
        variants.append(t[:-3] + "y")
    elif re.search(r"(?:ch|sh|x|z|ss)es$", t):
        variants.append(t[:-2])
    elif t.endswith("ss"):
        variants.append(t + "es")
    elif _NOT_PLURAL.search(t) or t.endswith(("ed", "ing")):
        pass
    elif t.endswith("s"):
        variants.append(t[:-1])
    elif t.endswith("y") and t[-2] not in "aeiou":
        variants.append(t[:-1] + "ies")
    elif re.search(r"(?:ch|sh|x|z)$", t):
        variants.append(t + "es")
    else:
        variants.append(t + "s")
    return list(dict.fromkeys(variants))


def term_groups(query: str) -> list[list[str]]:
    """One group per distinct query term (at most MAX_QUERY_TERMS): the term and its variants."""
    terms = list(dict.fromkeys(t.casefold() for t in re.findall(r"[\w]+", query, flags=re.UNICODE)))
    return [term_variants(t) for t in terms[:MAX_QUERY_TERMS]]


def _term_clause(group: list[str]) -> dict:
    return {"text": {"query": group[0] if len(group) == 1 else group, "path": SEARCH_FIELDS}}


def phrase_span(query: str) -> str:
    """The query from its first to its last content word, keeping the small words in between, for the
    exact-phrase boost: "Differentiate between friend function and friend class" keeps "and", which
    keyword_query() removes, so a paper printing that exact question ranks first. Only ever a boost."""
    terms = re.findall(r"[\w]+", _PERIOD_PHRASE.sub(" ", query), flags=re.UNICODE)
    content = [i for i, t in enumerate(terms) if t.casefold() not in FILLER_TERMS]
    if not content:
        return " ".join(terms)
    return " ".join(terms[content[0]:content[-1] + 1])


def _normalized_phrase(value: str) -> str:
    return " ".join(re.findall(r"[\w]+", value.casefold(), flags=re.UNICODE))


def _text_search_phrase(query: str) -> str:
    terms = re.findall(r"[\w]+", query, flags=re.UNICODE)
    phrase = " ".join(terms)
    if len(terms) > 1:
        return f'"{phrase}"'
    return phrase or query


def _atlas_search(db: Database, query: str, limit: int, filters: dict[str, Any],
                  index_name: str = TEXT_INDEX_NAME, phrase: str | None = None) -> list[dict]:
    phrase = phrase or query
    pipeline: list[dict] = [
        {"$search": {
            "index": index_name,
            "compound": {
                # Every term is required (the precision of the former matchCriteria "all"), but a term
                # matches in its singular or plural form.
                "must": [_term_clause(group) for group in term_groups(query)],
                "should": [
                    {
                        "phrase": {
                            "query": phrase,
                            "path": "file_name",
                            "score": {"boost": {"value": 20}},
                        }
                    },
                    {
                        "phrase": {
                            "query": phrase,
                            "path": "document_name",
                            "score": {"boost": {"value": 16}},
                        }
                    },
                    {
                        "phrase": {
                            "query": phrase,
                            "path": "text",
                            "score": {"boost": {"value": 5}},
                        }
                    },
                    {
                        "phrase": {
                            "query": phrase,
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
    groups = term_groups(query)
    if len(groups) < RELAXED_MIN_TERMS:
        return []
    pipeline: list[dict] = [
        {"$search": {
            "index": index_name,
            "compound": {
                "should": [_term_clause(group) for group in groups],
                "minimumShouldMatch": relaxed_minimum_match(len(groups)),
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
    phrase = phrase_span(query)
    query = keyword_query(query)
    atlas_failed = False
    try:
        atlas_results = _atlas_search(db, query, limit, filters, index_name=index_name, phrase=phrase)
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
