"""Display-only clean-up of OCR question text. Nothing here changes stored documents, extracted question text,
comparison/normalisation, repeat counts or citations: callers keep the original `text` and add the
`display_text` / `ocr_quality` produced here.

Rules (conservative, never invents words):
- A trailing run of OCR debris (stray symbols, 1-2 letter capitalised fragments such as "Vi"/"Ms",
  letter-digit scraps such as "P3", isolated punctuation) is cut when at least 60% of that run is noise,
  and replaced by a visible "[unreadable text omitted]" marker. A tail holding a bare number (matrix rows,
  values) is never cut; marks / course-outcome tags ([5], [CO2]) are neutral.
- Isolated symbol-only tokens inside the text are kept (they may be mathematics: "A + B", "x = 5").
- Text whose remaining tokens are still >= 15% noise is flagged ocr_quality="partial", so the reader is told
  the scan is partly unreadable instead of the text being presented as accurate."""
import re

OMITTED = "[unreadable text omitted]"
# Short words that are real English / exam vocabulary (lower-case compare); everything else of length <= 2
# that is capitalised oddly (e.g. "Vi", "Ms", "Va") counts as OCR noise in a trailing run.
_SHORT_WORDS = {"a", "an", "as", "at", "be", "by", "do", "go", "if", "in", "is", "it", "me", "my", "no", "of",
                "on", "or", "so", "to", "up", "us", "we", "i", "ii", "iii", "iv", "v", "vi", "x", "y", "z",
                "n", "k", "m", "t", "s", "e", "c", "d", "f", "g", "h", "p", "q", "r", "b", "o", "l", "u", "w"}
_SYMBOL_NOISE = re.compile(r"^[^\w]+$")
_ODD_CHARS = re.compile(r"[©®¢°»«¥€£§¶†‡™~|@]")
_LETTER_DIGIT = re.compile(r"^(?=.*[A-Za-z])(?=.*\d)[A-Za-z0-9]{1,3}$")     # "P3", "B2" scraps (short only)


_MATH_TOKEN = re.compile(r"^[-+*/=<>^%×÷()\[\],.]+$")


def _is_math(tok: str) -> bool:
    return bool(_MATH_TOKEN.match(tok)) and any(ch in tok for ch in "+-*/=<>^%×÷")


def _noise_flags(tokens: list[str]) -> list[bool]:
    """Noise flag per token; mathematics (operators, and letter-digit terms such as x4, 3x2 or D2 next to an
    operator or inside an expression with '=') is never noise."""
    has_equation = any("=" in t for t in tokens)
    has_alnum = lambda j: 0 <= j < len(tokens) and bool(re.search(r"[A-Za-z0-9]", tokens[j]))
    flags = []
    for i, tok in enumerate(tokens):
        near_math = any(_is_math(tokens[j]) or "=" in tokens[j] for j in (i - 1, i + 1) if 0 <= j < len(tokens))
        if _is_neutral(tok):
            flags.append(None)
        elif _is_math(tok):
            # An operator is mathematics only between two operands ("A + B"); "representation. + ." is debris.
            flags.append(not (has_alnum(i - 1) and has_alnum(i + 1)))
        elif _LETTER_DIGIT.match(tok.strip(".,;:!?()[]{}\"'“”‘’")) and (near_math or has_equation):
            flags.append(False)
        elif set(tok) == {"|"} and any(_NUMBER.match(tokens[j]) for j in (i - 1, i + 1) if 0 <= j < len(tokens)):
            flags.append(False)                    # matrix / determinant bars: "| 2 1 | | 1 3 |"
        else:
            flags.append(_token_noise(tok))
    return flags


_VARIABLE = re.compile(r"^\(?[A-Za-z]\d\)?[.,;:]?$")    # x1, V1, (T2) - or an OCR scrap such as "P3"
_NEUTRAL = {".", ","}
# Marks and course-outcome tags printed after a question: [5], (5), [5M], [CO2], (CO4), [BL3], PO1.
_ANNOTATION = re.compile(r"^(?:[\[(](?:\d{1,2}\s*(?:M|marks?)?|(?:CO|BL|PO|PSO|L|K)\s*\d{1,2})[\])]"
                         r"|(?:CO|BL|PO|PSO)\d{1,2})[.,;:]?$", re.IGNORECASE)
# A bare number ("2", "0.125", "-3"): real content. A tail holding one is never cut, only labelled.
_NUMBER = re.compile(r"^-?\d+(?:\.\d+)?[.,;:]?$")


def _is_neutral(tok: str) -> bool:
    """Tokens that are evidence neither of OCR noise nor of clean text: a spaced-out full stop or comma,
    a letter+digit token (a subscripted variable such as x1, or an OCR scrap such as P3), and a marks or
    course-outcome tag. They are ignored when measuring noise, so they neither trigger nor prevent trimming."""
    return tok in _NEUTRAL or bool(_VARIABLE.match(tok)) or bool(_ANNOTATION.match(tok))


def _token_noise(tok: str) -> bool:
    if tok in ("&", "and/or", "/"):
        return False
    core = tok.strip(".,;:!?()[]{}\"'“”‘’")
    if not core:
        return bool(_SYMBOL_NOISE.match(tok)) and tok not in ("?", ".", ")")
    if _ODD_CHARS.search(tok):
        return True
    if _SYMBOL_NOISE.match(core):
        return True
    if _LETTER_DIGIT.match(core):
        return True
    if core.isalpha() and len(core) <= 2 and core.lower() not in _SHORT_WORDS:
        return True
    if core.isalpha() and len(core) == 2 and core[0].isupper() and core[1].islower() and core.lower() not in {
            "an", "as", "at", "be", "by", "do", "if", "in", "is", "it", "no", "of", "on", "or", "so", "to", "we"}:
        return True
    return False


def present(text: str) -> dict:
    """{"display_text", "ocr_quality": "good"|"partial", "trimmed": bool} for one extracted question."""
    tokens = (text or "").split()
    if not tokens:
        return {"display_text": text or "", "ocr_quality": "good", "trimmed": False}
    flags = _noise_flags(tokens)
    cut = None
    # Longest trailing run (>= 2 noise tokens, within the second half of the text) that is mostly noise and
    # starts with a noise token; at least 5 tokens of question text must remain.
    for start in range(max(1, len(tokens) // 2), len(tokens) - 1):
        tail = [f for f in flags[start:] if f is not None]
        noisy = sum(tail)
        if any(_NUMBER.match(t) for t in tokens[start:]):
            continue                               # numbers are content (matrix rows, values): never cut
        if noisy >= 2 and tail and noisy / len(tail) >= 0.6 and flags[start] is True and start >= 5:
            cut = start
            break
    kept_flags = [f for f in (flags[:cut] if cut is not None else flags) if f is not None]
    display = " ".join(tokens)                     # nothing cut: shown exactly as extracted
    if cut is not None:
        display = f"{' '.join(tokens[:cut]).rstrip(' ,;:|~-')} {OMITTED}"
    ratio = sum(kept_flags) / len(kept_flags) if kept_flags else 0.0
    # A garbled phrase ("wh ; OR at is" for "What is") is two noise tokens close together.
    garbled_phrase = any(sum(kept_flags[i:i + 5]) >= 2 for i in range(len(kept_flags)))
    quality = "partial" if (cut is not None or ratio >= 0.15 or garbled_phrase) else "good"
    return {"display_text": display, "ocr_quality": quality, "trimmed": cut is not None}


# Thresholds measured on the indexed corpus (2,205 chunks): the median OCR chunk scores 0.07 and the
# median digital chunk 0.02; 0.15 is the 90th percentile of OCR chunks and 0.25 the 97th.
PARTIAL_NOISE = 0.15
LOW_NOISE = 0.25


def noise_ratio(text: str) -> float:
    """Share of scored tokens that look like OCR noise (0.0 when there is nothing to score)."""
    flags = [f for f in _noise_flags((text or "").split()) if f is not None]
    return sum(flags) / len(flags) if flags else 0.0


def extraction_quality(text: str) -> str:
    """"good", "partial" or "low" for a whole extracted passage (a flag, never a correction)."""
    ratio = noise_ratio(text)
    return "low" if ratio >= LOW_NOISE else "partial" if ratio >= PARTIAL_NOISE else "good"


def with_display(item: dict, key: str = "text") -> dict:
    """Return a copy of a result dict with display fields for its `key` text; the original text is kept."""
    shown = present(item.get(key) or "")
    return {**item, "display_text": shown["display_text"], "ocr_quality": shown["ocr_quality"]}
