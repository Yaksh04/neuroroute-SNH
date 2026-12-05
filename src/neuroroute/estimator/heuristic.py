from collections.abc import Sequence

from .base import Estimator, EstimatorOutput, Risk
from .features import extract_features


class HeuristicEstimator(Estimator):
    def estimate(self, query: str, attachments: Sequence[str] = ()) -> EstimatorOutput:
        features = extract_features(query, attachments)
        needs_tool = features.has_arithmetic or bool(
            features.math_keywords
            and (features.digit_count or features.question_type == "instruction")
        )
        needs_retrieval = (
            features.retrieval_hint
            or features.question_type == "lookup"
            or features.high_stakes
        )
        difficulty = round(
            min(
                1.0,
                0.1
                + min(features.length / 750, 0.4)
                + min(features.digit_count / 50, 0.2)
                + 0.18 * needs_tool
                + 0.12 * needs_retrieval
                + 0.2 * features.has_attachments
                + 0.1 * (features.question_type == "explanation"),
            ),
            2,
        )
        risk: Risk = "medium" if difficulty >= 0.55 else "low"
        if features.high_stakes:
            risk = "high"

        reasons = [f"{features.question_type} query with {features.length} characters"]
        if needs_tool:
            reasons.append("arithmetic signals")
        if needs_retrieval:
            reasons.append("lookup signals")
        if features.has_attachments:
            reasons.append(f"attachment present with {features.modality} modality")
        if features.high_stakes:
            reasons.append("high-stakes terms")

        return EstimatorOutput(
            difficulty=difficulty,
            risk=risk,
            needs_retrieval=needs_retrieval,
            needs_tool=needs_tool,
            modality=features.modality,
            rationale=", ".join(reasons),
        )
