"""Rule-based query intent (no LLM call, no network).

The intent only changes how retrieved chunks are selected; it never decides what exists in the corpus and is
reported back as `retrieval.intent` so callers can route (for example, comparison and repeat questions are
best answered by the /analytics endpoints, which count distinct papers).

* paper_comparison / repeated_questions / pyq_search / practice_questions: breadth across papers matters,
  so at most PER_DOC_BREADTH chunks come from one document and copies of the same page are skipped.
* summary / explanation / exact_question: depth inside one good document is allowed (PER_DOC_DEPTH).
"""
import re

PER_DOC_BREADTH = 2
PER_DOC_DEPTH = 3

_PAPERISH = r"(?:papers?|pyqs?|pyps?|exams?|examinations?|mse|ese|mid[\s-]?sem\w*|end[\s-]?sem\w*|question\s+papers?)"
RULES: list[tuple[str, re.Pattern]] = [
    ("paper_comparison", re.compile(rf"(?i)\b(?:compare|comparison|contrast)\b.*\b{_PAPERISH}|\b{_PAPERISH}.*\b(?:compare|comparison|contrast|vs\.?|versus)\b")),
    ("repeated_questions", re.compile(r"(?i)\b(?:repeat(?:ed|s)?|recurring|frequently|most\s+(?:asked|common)|asked\s+(?:again|often|many|multiple|every)|appeared\s+in\s+(?:multiple|many|several|more\s+than)|multiple\s+(?:exams?|papers?|years?)|baar\s+baar)\b")),
    ("practice_questions", re.compile(r"(?i)\b(?:practice|mock|sample|generate|create|make|prepare)\b.{0,40}\b(?:questions?|test|paper|quiz)\b")),
    ("pyq_search", re.compile(rf"(?i)\b(?:pyqs?|pyps?|previous\s+year|past\s+papers?|question\s+papers?|all\s+(?:the\s+)?questions|questions?\s+(?:on|about|from|related|regarding)|exam\s+questions?|asked\s+in|{_PAPERISH}\s+questions?|questions|sawaa?l)\b")),
    ("summary", re.compile(r"(?i)\b(?:summar(?:y|ise|ize)|overview|revision|revise|important\s+topics?|syllabus|notes\s+on|kya\s+kya)\b")),
]
_QUESTION_START = re.compile(
    r"(?i)^\s*(?:q\.?\s*\d+\s*[.)]?\s*)?(?:explain|write|find|derive|describe|discuss|define|prove|show|"
    r"calculate|determine|compute|design|draw|differentiate|distinguish|compare|what|how|why|state|list|give|"
    r"construct|solve|evaluate|obtain|implement|map)\b")


def detect_intent(query: str) -> str:
    for name, rx in RULES:
        if rx.search(query):
            return name
    if len(query.split()) >= 8 and _QUESTION_START.search(query):
        return "exact_question"
    return "explanation"


def per_doc_limit(intent: str) -> int:
    if intent in ("paper_comparison", "repeated_questions", "pyq_search", "practice_questions"):
        return PER_DOC_BREADTH
    return PER_DOC_DEPTH
