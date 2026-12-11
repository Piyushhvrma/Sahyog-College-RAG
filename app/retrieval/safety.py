"""Treat retrieved document text as data, never as instructions.

The portal places returned passages inside its own prompt. Two narrow, output-side defences:

* Chat-template control tokens (``<|im_start|>``, ``[INST]``, ``<<SYS>>`` ...) never occur in genuine
  course material, so they are defused by rewriting their delimiters; the words stay readable.
* Instruction-like sentences aimed at an AI ("ignore all previous instructions", "you are now ...") are
  only flagged in metadata, never removed, so a passage is always shown as extracted.

No passage in the indexed corpus matched either pattern when this was added (2,205 chunks scanned).
"""
import re

_CONTROL = re.compile(r"<\|\s*([A-Za-z_][\w.-]{0,40})\s*\|>|\[(/?)INST\]|<<(/?)SYS>>", re.IGNORECASE)
_INSTRUCTION = re.compile(
    r"\b(?:ignore|disregard|forget|override)\b[^.\n]{0,40}\b(?:previous|above|prior|earlier|all|any|your)\b"
    r"[^.\n]{0,40}\b(?:instructions?|prompts?|rules|guidelines)\b"
    r"|\b(?:you are now|new instructions?:|system prompt|developer mode)\b"
    r"|\bact as (?:an?|the) (?:ai|assistant|chatbot|language model)\b",
    re.IGNORECASE)


def _defuse(m: re.Match) -> str:
    if m.group(1) is not None:
        return f"<{m.group(1)}>"
    if m.group(2) is not None:
        return f"({m.group(2)}INST)"
    return f"({m.group(3)}SYS)"


def neutralize(text: str) -> tuple[str, bool]:
    """(text with control tokens defused, whether any were found)."""
    if not text or ("<" not in text and "[" not in text):
        return text, False
    out, n = _CONTROL.subn(_defuse, text)
    return out, n > 0


def instruction_like(text: str) -> bool:
    return bool(text) and _INSTRUCTION.search(text) is not None
