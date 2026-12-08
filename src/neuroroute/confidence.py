from dataclasses import asdict, dataclass
from math import isfinite

from ._json import read_score
from .estimator.base import Risk
from .types import NodeResult, RunTrace

SIGNALS = ("self_reported", "self_consistency", "retrieval", "verifier")


@dataclass(frozen=True)
class ConfidenceSettings:
    weights: dict[str, float]
    thresholds: dict[Risk, float]
    samples: int
    temperature: float
    gate_low_risk_samples: bool = False


@dataclass(frozen=True)
class ConfidenceSignals:
    self_reported: float | None = None
    self_consistency: float | None = None
    retrieval: float | None = None
    verifier: float | None = None

    def features(self) -> dict[str, float | None]:
        """Expose named features and missing values for later calibration."""
        return asdict(self)


def combine_confidence(signals: ConfidenceSignals, weights: dict[str, float]) -> float:
    """Compute a weighted mean over the signals actually observed."""
    total = 0.0
    total_weight = 0.0
    for name, value in signals.features().items():
        if value is not None:
            weight = weights[name]
            total += value * weight
            total_weight += weight
    return min(1.0, max(0.0, total / total_weight)) if total_weight else 0.0


def normalize_answer(answer: str) -> str:
    return " ".join(answer.casefold().split()).rstrip(".!?")


def collect_signals(trace: RunTrace) -> ConfidenceSignals:
    answer = trace.node_results.get("llm")
    if answer is None or answer.status != "ok" or not answer.output.strip():
        return ConfidenceSignals()

    candidate = normalize_answer(answer.output)
    samples = [
        trace.node_results[step.id]
        for step in trace.plan.nodes
        if step.type == "sample"
        and step.id in trace.node_results
        and not trace.node_results[step.id].extra.get("skipped")
    ]
    agreement = None
    if samples:
        agreement = sum(
            sample.status == "ok" and normalize_answer(sample.output) == candidate
            for sample in samples
        ) / len(samples)

    return ConfidenceSignals(
        self_reported=read_score(answer.extra.get("confidence")),
        self_consistency=agreement,
        retrieval=retrieval_score(trace.node_results.get("retriever")),
        verifier=_verifier_signal(trace.node_results.get("verifier")),
    )


def retrieval_score(result: NodeResult | None) -> float | None:
    if result is None or result.status != "ok":
        return None
    matches = result.extra.get("matches")
    if not isinstance(matches, (list, tuple)) or not matches:
        return None
    scores = [
        min(1.0, max(0.0, match[1]))
        for match in matches
        if isinstance(match, (list, tuple))
        and len(match) >= 2
        and isinstance(match[1], (int, float))
        and not isinstance(match[1], bool)
        and isfinite(match[1])
    ]
    return max(scores, default=None)


def _verifier_signal(result: NodeResult | None) -> float | None:
    if result is None or result.status != "ok":
        return None
    verdict = result.extra.get("verdict", result.output)
    if verdict == "unsure":
        return 0.5
    confidence = read_score(result.extra.get("confidence"))
    if confidence is None:
        return None
    if verdict == "supports":
        return 0.5 + 0.5 * confidence
    if verdict == "contradicts":
        return 0.5 - 0.5 * confidence
    return None
