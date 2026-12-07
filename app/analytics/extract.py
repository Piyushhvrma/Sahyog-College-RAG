"""Deterministic extraction from stored chunk text: printed exam headers and individual questions.

Nothing here guesses: every field is either read from text (header/file name/folder) and labelled with its
source, or left as None."""
import re
from typing import Optional

from app.analytics.catalog import match_header

# --- exam header fields ------------------------------------------------------------------------------
_STOP = (r"code|course\s*code|sub(?:ject)?\s*code|time|duration|max(?:imum)?\.?\s*marks|branch|semester|sem|date|"
         r"full\s*marks|roll|note|instructions?|paper\s*code|department|dept|programme|program|b\.?\s?tech|"
         r"min(?:imum)?\.?\s*(?:pass\s*)?marks|total\s*marks|hours?|hrs|session|scheme|cbcs|class|year|unit")
SUBJECT_HEADER = re.compile(
    r"(?i)\b(?:subject|sub|course|paper)\s*(?:name|title)?\s*[:;\-–.]\s*(.{3,80}?)"
    rf"(?=\s+\(?(?:{_STOP})\b|\s*\(|$)")
COURSE_CODE = re.compile(r"(?<![A-Za-z0-9])([A-Z1Il]{2})\s?(\d{6})\s?([A-Z1Il]{2})(?![A-Za-z0-9])")
EXAM_TYPES = (
    ("mid", re.compile(r"(?i)\bmid[\s-]*(?:sem(?:ester)?|term)\b|\bm\.?\s?s\.?\s?e\b|\bmidsem\b")),
    ("end", re.compile(r"(?i)\bend[\s-]*(?:sem(?:ester)?|term)\b|\be\.?\s?s\.?\s?e\b|\bendsem\b|\bfinal\s+exam")),
    ("class test", re.compile(r"(?i)\bclass\s*test\b|\bunit\s*test\b")),
    ("supplementary", re.compile(r"(?i)\bsupplementary\b|\bback\s*paper\b|\bre-?exam\b")),
)
SESSION = re.compile(r"(?i)\b(autumn|fall|spring|summer|winter|jan(?:uary)?|feb(?:ruary)?|march|april|may|june?|"
                     r"july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b"
                     r"[\s,.\-'’/]*(?:\d{1,2}(?:st|nd|rd|th)?[\s,.\-]*)?((?:19|20)\d{2})")
NUMERIC_DATE = re.compile(r"\b(\d{1,2})[./-](\d{1,2})[./-]((?:19|20)\d{2})\b")
ACADEMIC_YEAR = re.compile(r"\b(20\d{2})\s*[-–/]\s*(\d{2}|20\d{2})\b")
SPRING_MONTHS = {"jan", "feb", "mar", "apr", "may", "jun", "spr", "sum"}
_SEM_WORDS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
              "i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8}
SEMESTER = re.compile(r"(?i)\b(?:\(\s*)?(first|second|third|fourth|fifth|sixth|seventh|eighth|viii|vii|vi|iv|v|iii|ii|i|"
                      r"[1-8])(?:st|nd|rd|th|'?\"?)?\s*\)?\s*(?:sem(?:ester)?|semenster|senmester)\b")
# Full names match in any case; abbreviations only in capitals ("IT" is a branch, "it" is a pronoun).
BRANCH_NAMES = (
    ("IT", r"(?i:information\s+technology)|\bIT\b"), ("CSE", r"(?i:computer\s+science)|\bCSE?\b"),
    ("ECE", r"(?i:electronics\s*(?:&|and)\s*communication)|\bECE\b"),
    ("EE", r"(?i:electrical\s+engineering)|\bEE\b|\bELE\b"),
    ("ME", r"(?i:mechanical)|\bMECH?\b"), ("CE", r"(?i:\bcivil)"), ("MINING", r"(?i:mining)"),
    ("MME", r"(?i:metallurg)|\bMME\b"), ("CHE", r"(?i:chemical\s+engineering)|\bCHEM?\b"),
    ("BT", r"(?i:bio\s?tech)|\bBT\b|\bBOT\b"), ("BME", r"(?i:bio\s?medical)|\bBME\b"),
)
FOLDER_BRANCHES = (
    ("IT", r"information technology|^it$"), ("CSE", r"computer science"), ("ECE", r"electronics and communication|^ece$"),
    ("EE", r"electrical"), ("ME", r"mechanical"), ("CE", r"\bcivil"), ("MINING", r"mining"),
    ("MME", r"metallurg"), ("CHE", r"chemical"), ("BT", r"bio ?tech"), ("BME", r"bio ?medical"))


def term_of(month: str, year: str) -> tuple[str, str]:
    """('Nov', '2022') -> ('Autumn 2022', 'Nov 2022'); Jan-Jun and 'Spring' are the Spring term."""
    mon = month.lower()[:3]
    if mon == "fal":
        mon = "aut"
    season = "Spring" if mon in SPRING_MONTHS else "Autumn"
    label = f"{month[:1].upper()}{month[1:3].lower()} {year}" if mon not in ("aut", "spr", "sum", "win") \
        else f"{season} {year}"
    return f"{season} {year}", label


def read_session(text: str) -> Optional[dict]:
    m = SESSION.search(text)
    if m:
        term, label = term_of(m.group(1), m.group(2))
        return {"term": term, "label": label, "source": "header"}
    d = NUMERIC_DATE.search(text)
    if d and 1 <= int(d.group(2)) <= 12:
        months = "jan feb mar apr may jun jul aug sep oct nov dec".split()
        term, label = term_of(months[int(d.group(2)) - 1], d.group(3))
        return {"term": term, "label": label, "source": "header date"}
    return None


def read_exam_type(text: str) -> Optional[str]:
    for name, rx in EXAM_TYPES:
        if rx.search(text):
            return name
    return None


def read_semester(text: str) -> Optional[int]:
    m = SEMESTER.search(text)
    if not m:
        return None
    word = m.group(1).lower()
    return int(word) if word.isdigit() else _SEM_WORDS.get(word)


def read_branches(text: str) -> set[str]:
    m = re.search(r"(?i)(?:branch(?:es)?|department\s+of|dept\.?\s*(?:of)?)\s*[:;\-]?\s*(.{2,90}?)(?=\s+(?:time|max|subject|"
                  r"sem|code|roll|duration|b\.?\s?tech|note|course)\b|$)", text)
    if not m:
        return set()
    return {code for code, rx in BRANCH_NAMES if re.search(rx, m.group(1))}


def read_course_code(text: str) -> Optional[str]:
    for m in COURSE_CODE.finditer(text):
        fix = lambda s: s.replace("1", "I").replace("l", "I")
        a, digits, b = fix(m.group(1)), m.group(2), fix(m.group(3))
        if a == b and a.isalpha():
            return f"{a}{digits}{b}"
    return None


def folder_branch(path: str) -> Optional[str]:
    segs = [s.strip().lower() for s in path.split("/")[:-1]]
    if segs and segs[0] == "1st year":
        return None
    for code, rx in FOLDER_BRANCHES:
        if any(re.search(rx, s) for s in segs):
            return code
    return None


def folder_semester(path: str) -> Optional[int]:
    hay = " / ".join(path.split("/")[:-1])
    m = re.search(r"(?i)\b([1-8])(?:st|nd|rd|th)?[\s_-]*sem", hay) or re.search(r"(?i)\bsem[\s_-]*([1-8])\b", hay)
    return int(m.group(1)) if m else None


def first_year_folder(path: str) -> bool:
    return path.lower().startswith("1st year")


def subject_from_name(path: str):
    """Catalogue subject named by the file name or a folder segment (inferred, never from text)."""
    parts = [re.sub(r"\.[A-Za-z0-9]{2,5}$", "", p) for p in reversed(path.split("/"))]
    for part in parts:
        s = match_header(part)
        if s:
            return s
    return None


def session_from_name(path: str) -> Optional[dict]:
    s = read_session(path.split("/")[-1])
    if s:
        s["source"] = "file name"
    return s


# --- questions ------------------------------------------------------------------------------------------
_MARKER = (r"Q\s*[.\-:]?\s*(?:no\.?\s*)?\d{1,2}\b|Que(?:stion)?s?\s*[.\-:]?\s*(?:no\.?\s*)?\d{1,2}\b|"
           r"\d{1,2}\s*[.)]\s+(?=[A-Z(])|\(?[a-h]\)\s|\([ivx]{1,4}\)\s|[ivx]{1,4}\)\s")
SPLIT = re.compile(rf"(?:(?<=\s)|(?<=[_|])|^)(?=(?:{_MARKER}))|(?<=\])\s+(?=[A-Z])", re.I)
LEAD = re.compile(r"^(?:Q\s*[.\-:]?\s*(?:no\.?\s*)?(\d{1,2})|Que(?:stion)?s?\s*[.\-:]?\s*(?:no\.?\s*)?(\d{1,2})|"
                  r"(\d{1,2})\s*[.)]|\(?([a-h])\)|\(?([ivx]{1,4})\))\s*[.:)\-]*\s*", re.I)
MARKS = re.compile(r"\[[^\]]{0,25}\]|\(\s*\d+(?:\.\d+)?\s*(?:marks?|m)?\s*\)|\b\d+\s*marks?\b|\bCO\s*\d\b|"
                   r"\bBL\s*\d\b|\bL\d\b|\bK\d\b|\[REDACTED\]", re.I)
QVERB = re.compile(r"(?i)\b(explain|define|derive|what|why|how|describe|discuss|find|calculate|determine|compare|"
                   r"differentiate|distinguish|write|draw|prove|show|list|state|design|construct|evaluate|solve|"
                   r"illustrate|classify|estimate|obtain|enumerate|elaborate|analy[sz]e|briefly|give|sketch|"
                   r"implement|compute|convert|identify|mention|justify|outline|develop|apply|simplify|verify|"
                   r"create|sort|insert|delete|trace|perform|plot|test|check|predict|recommend|deduce)\b")
INSTRUCTION = re.compile(
    r"(?i)\b(?:assume\s+(?:any\s+)?(?:missing|suitable)\s+data|neat\s+sketch|all\s+questions\s+(?:are|carry)|"
    r"attempt\s+(?:any|all)|answer\s+(?:any|all)|roll\s+(?:no|number)|quality\s+is\s+what\s+matters|"
    r"solve\s+all\s+parts|figures?\s+(?:on|in)\s+the\s+right|marks?\s+are\s+indicated|write\s+your|"
    r"symbols\s+have\s+their\s+usual|answers?\s+(?:shall|should|must)\s+be|missing\s+data|compulsory|"
    r"do\s+not\s+write|each\s+question\s+carries|time\s+allowed|max(?:imum)?\.?\s*marks|"
    r"attempted\s+at\s+one\s+place|blooms?\s*\|?\s*(?:no|level|taxonomy)|course\s*\|?\s*outcome)")
HEADERISH = re.compile(r"(?i)national\s+institute\s+of\s+technology|\bsubject\s*[:;]|\bbranch\s*[:;]|"
                       r"\bsemester\s+examination\b|\bexamination,\s")
STOPWORDS = set("""a an the of to in on for and or is are be by with from as at that this these those it its into which
what why how when where who whom whose can could would should will shall may might must do does did done using use
used any all each every both either between about following given suitable neat diagram diagrams example examples
explain define derive describe discuss find calculate determine compare differentiate distinguish write draw prove
show list state design construct evaluate solve illustrate classify estimate obtain enumerate elaborate analyse
analyze briefly give sketch implement compute convert identify mention justify outline develop apply simplify verify
also its their there here than then so if not no yes your you we our one two three four five six part parts brief
short note notes answer question questions marks mark help necessary assume data detail details detailed various
different type types term terms significance importance role main major basic important concept concepts meant
mean means respect well following figure fig shown below above create perform""".split())


def normalize(text: str) -> str:
    """Comparison form: lower case letters/digits only (OCR punctuation, spacing and case removed)."""
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def masked(norm: str) -> str:
    return re.sub(r"\d+", "#", norm)


def content_words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]+", text.casefold()) if w not in STOPWORDS and len(w) > 2]


def split_questions(text: str) -> list[dict]:
    """Question units from one page's text: {"number", "text", "uncertain"}.

    Fragments without a question verb are joined to the previous unit (a sub-part or a continued line);
    headers and instructions are dropped; units longer than 90 words (likely two questions merged by OCR)
    are kept but marked uncertain and excluded from repeat comparison."""
    flat = " ".join(text.split())
    out: list[dict] = []
    parent = None
    for piece in SPLIT.split(flat):
        if not piece or not piece.strip():
            continue
        lead = LEAD.match(piece.strip())
        number = None
        if lead:
            main = lead.group(1) or lead.group(2) or lead.group(3)
            sub = lead.group(4) or lead.group(5)
            if main:
                parent = main
                number = f"Q{main}"
            elif sub:
                number = f"Q{parent}({sub.lower()})" if parent else f"({sub.lower()})"
        body = MARKS.sub(" ", LEAD.sub("", piece.strip(), count=1)).strip(" .:;-|_")
        body = " ".join(body.split())
        if not body or INSTRUCTION.search(body) or HEADERISH.search(body):
            continue
        words = body.split()
        if (len(words) < 6 or not QVERB.search(body)) and out and not lead:
            out[-1]["text"] = f"{out[-1]['text']} {body}"
            continue
        if len(words) < 6 or not QVERB.search(body) or len(set(content_words(body))) < 3:
            continue
        out.append({"number": number, "text": body})
    for unit in out:
        words = unit["text"].split()
        unit["uncertain"] = (
            len(words) > 90                                                    # two questions merged by OCR
            or (unit["text"][:1].islower() and not QVERB.match(unit["text"]))  # starts mid-sentence
            or (len(words) < 12 and bool(CONTEXT_REF.search(unit["text"]))))   # "... of this code"
    return out


# Short sub-parts that only make sense with their parent question ("Find the parity check matrix of this
# code") are not comparable on their own.
CONTEXT_REF = re.compile(r"(?i)\b(?:this|above|given|these|particular|such|same)\b")


def _closest(window: str, anchor: int, finder):
    """Apply `finder` to the header text nearest the anchor first: in a compilation the window can also hold
    the tail of the previous paper (with its own date or exam type)."""
    near = window[max(0, anchor - 160):anchor + 260]
    found = finder(near)
    return found if found not in (None, set()) else finder(window[anchor:])


def header_fields(window: str, anchor: int = 0) -> dict:
    """Paper fields printed in a header window; `anchor` is the subject line's offset within the window."""
    ay = ACADEMIC_YEAR.search(window[max(0, anchor - 160):anchor + 260])
    return {"exam_type": _closest(window, anchor, read_exam_type),
            "session": _closest(window, anchor, read_session),
            "semester": _closest(window, anchor, read_semester),
            "branches": _closest(window, anchor, read_branches) or set(),
            "course_code": _closest(window, anchor, read_course_code),
            "academic_year": f"{ay.group(1)}-{ay.group(2)[-2:]}" if ay else None}
