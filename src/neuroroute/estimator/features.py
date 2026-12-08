import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from .base import Modality

QuestionType = Literal[
    "factual", "lookup", "explanation", "yes_no", "instruction", "other"
]

_WORDS = re.compile(r"[^\W\d_]+")
_ARITHMETIC = re.compile(
    r"(?<![\w./-])\d+(?:\.\d+)?\s*(?:\*\*|//|[+*/×÷%−-])"
    r"\s*-?\d+(?:\.\d+)?(?![\w/-]|\.\d)"
)
_MATH_KEYWORDS = frozenset(
    {
        "add",
        "average",
        "calculate",
        "compute",
        "divide",
        "equation",
        "evaluate",
        "multiply",
        "percentage",
        "product",
        "ratio",
        "solve",
        "subtract",
        "sum",
    }
)
_LOOKUP_KEYWORDS = frozenset(
    {"cite", "corpus", "current", "document", "latest", "sources", "today"}
)
_HIGH_STAKES_KEYWORDS = frozenset(
    {"diagnosis", "dosage", "emergency", "investment", "lawsuit", "prescription"}
)


@dataclass(frozen=True)
class QueryFeatures:
    length: int
    digit_count: int
    math_keywords: tuple[str, ...]
    question_type: QuestionType
    has_attachments: bool
    modality: Modality
    has_arithmetic: bool
    retrieval_hint: bool
    high_stakes: bool

    @property
    def needs_tool(self) -> bool:
        return self.has_arithmetic or bool(
            self.math_keywords
            and (self.digit_count or self.question_type == "instruction")
        )


def extract_features(query: str, attachments: Sequence[str] = ()) -> QueryFeatures:
    """Extract local signals without opening attachments or making model calls."""
    words = _WORDS.findall(query.casefold())
    vocabulary = set(words)
    return QueryFeatures(
        length=len(query),
        digit_count=sum(character.isdigit() for character in query),
        math_keywords=tuple(sorted(vocabulary & _MATH_KEYWORDS)),
        question_type=_question_type(words),
        has_attachments=bool(attachments),
        modality=_attachment_modality(attachments),
        has_arithmetic=bool(_ARITHMETIC.search(query)),
        retrieval_hint=bool(vocabulary & _LOOKUP_KEYWORDS),
        high_stakes=bool(vocabulary & _HIGH_STAKES_KEYWORDS),
    )


def _question_type(words: list[str]) -> QuestionType:
    first = words[0] if words else ""
    if first in {"who", "where", "when", "which"}:
        return "lookup"
    if first == "what" or words[:2] in (["how", "many"], ["how", "much"]):
        return "factual"
    if first in {"how", "why", "explain"}:
        return "explanation"
    if first in {
        "is",
        "are",
        "do",
        "does",
        "did",
        "can",
        "could",
        "should",
        "will",
        "was",
        "were",
        "has",
        "have",
    }:
        return "yes_no"
    if first in _MATH_KEYWORDS or first in {
        "compare",
        "find",
        "list",
        "summarize",
        "write",
    }:
        return "instruction"
    return "other"


def _attachment_modality(attachments: Sequence[str]) -> Modality:
    for attachment in attachments:
        kind = attachment.strip().casefold().split("/", 1)[0]
        if kind == "image":
            return "image"
        if kind == "audio":
            return "audio"
    return "text"
