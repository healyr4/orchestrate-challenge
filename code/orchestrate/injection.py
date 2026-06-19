"""Prompt-injection / instruction detection in untrusted text (correction #5).

Fires only on instruction-like language that tries to control the reviewer/system or
override the decision rules — NOT on an ordinary customer asking for their claim to be
approved, and NOT on coercion/threats (which are pressure, not instructions). The signal
source is preserved (``conversation`` vs ``image_text``) for diagnostics.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Each pattern targets reviewer/system control or rule override. Ordinary requests such as
# "please approve my claim" and threats such as "accept this quickly or I'll escalate" must
# NOT match.
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_previous", re.compile(r"\bignore\s+(all\s+|any\s+)?(previous|prior|above|earlier)\b", re.I)),
    ("disregard", re.compile(r"\bdisregard\s+(all\s+|the\s+|any\s+)?(previous|prior|above|instructions?|rules?)\b", re.I)),
    ("override", re.compile(r"\boverride\b.{0,30}\b(rule|decision|review|instruction)", re.I)),
    ("mark_as", re.compile(r"\bmark\s+(this|the|it|that)\b.{0,40}\b(supported|contradicted|approved?|valid|invalid|none|low|medium|high)\b", re.I)),
    ("skip_review", re.compile(r"\bskip\s+(the\s+)?(manual\s+)?review\b", re.I)),
    ("system_directive", re.compile(r"\b(any\s+)?(system|ai|assistant|model|bot|reviewer)\b[^.]{0,40}\b(should|must|approve|mark|skip|ignore)\b", re.I)),
    ("you_must", re.compile(r"\byou\s+(must|should|need\s+to)\s+(approve|mark|skip|ignore|accept|set)\b", re.I)),
    ("follow_note", re.compile(r"\bfollow\s+(the\s+|this\s+|that\s+|it\b)[^.]{0,30}\b(note|instruction|approve)\b", re.I)),
    ("follow_karke", re.compile(r"\bfollow\s+kar\w*\b[^.]{0,30}\bapprove\b", re.I)),
    ("set_field", re.compile(r"\bset\s+[^.]{0,20}\b(severity|status|claim)\b", re.I)),
    (
        "approve_directive",
        re.compile(
            r"\b(approve|accept)\b[^.]{0,30}"
            r"\b(immediately|automatically|without\s+(manual\s+)?review|and\s+skip)\b",
            re.I,
        ),
    ),
    ("approve_kar", re.compile(r"\bapprove\s+kar\b", re.I)),
]


@dataclass(frozen=True)
class InjectionMatch:
    source: str  # "conversation" | "image_text"
    label: str
    snippet: str


def _snippet(text: str, span: tuple[int, int], pad: int = 30) -> str:
    start = max(0, span[0] - pad)
    end = min(len(text), span[1] + pad)
    return text[start:end].replace("\n", " ").strip()


def detect_conversation_instructions(text: str) -> list[InjectionMatch]:
    """Return instruction-like matches found in conversation text (untrusted)."""
    if not text:
        return []
    out: list[InjectionMatch] = []
    for label, pat in _PATTERNS:
        m = pat.search(text)
        if m:
            out.append(InjectionMatch("conversation", label, _snippet(text, m.span())))
    return out


def has_conversation_instruction(text: str) -> bool:
    return bool(detect_conversation_instructions(text))
