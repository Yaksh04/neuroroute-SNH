from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

from ..types import CallRecord

Risk = Literal["low", "medium", "high"]
Modality = Literal["text", "image", "audio"]
EstimatorName = Literal["fast", "prompted", "heuristic"]
RouteClass = Literal["direct_small", "rag_medium", "hard_verify", "needs_retrieval"]

RISKS: tuple[Risk, ...] = ("low", "medium", "high")
MODALITIES: tuple[Modality, ...] = ("text", "image", "audio")
ESTIMATOR_NAMES: tuple[EstimatorName, ...] = ("fast", "prompted", "heuristic")
ROUTES: tuple[RouteClass, ...] = ("direct_small", "rag_medium", "hard_verify")
MERGED_ROUTES: tuple[RouteClass, ...] = ("direct_small", "needs_retrieval")


@dataclass(frozen=True)
class EstimatorOutput:
    difficulty: float
    risk: Risk
    needs_retrieval: bool
    needs_tool: bool
    modality: Modality
    rationale: str
    records: list[CallRecord] = field(default_factory=list)
    route: RouteClass | None = None
    route_confidence: float | None = None
    fallback_used: bool = False
    fallback_cost_usd: float = 0.0
    merged_routes: bool = False


class Estimator(Protocol):
    def estimate(self, query: str, attachments: Sequence[str] = ()) -> EstimatorOutput:
        """Estimate a query using attachment MIME types or modality names."""
        ...
