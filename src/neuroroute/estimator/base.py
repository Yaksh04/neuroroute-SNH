from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

from ..types import CallRecord

Risk = Literal["low", "medium", "high"]
Modality = Literal["text", "image", "audio"]

RISKS: tuple[Risk, ...] = ("low", "medium", "high")
MODALITIES: tuple[Modality, ...] = ("text", "image", "audio")


@dataclass(frozen=True)
class EstimatorOutput:
    difficulty: float
    risk: Risk
    needs_retrieval: bool
    needs_tool: bool
    modality: Modality
    rationale: str
    records: list[CallRecord] = field(default_factory=list)


class Estimator(Protocol):
    def estimate(self, query: str, attachments: Sequence[str] = ()) -> EstimatorOutput:
        """Estimate a query using attachment MIME types or modality names."""
        ...
