from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Protocol, cast, get_args, runtime_checkable

import joblib
import numpy as np
from numpy.typing import NDArray

from ..config import ConfigError
from ..types import CallRecord
from .base import (
    MERGED_ROUTES,
    MODALITIES,
    ROUTES,
    Estimator,
    EstimatorOutput,
    RouteClass,
)
from .features import _MATH_KEYWORDS, QueryFeatures, QuestionType, extract_features

if TYPE_CHECKING:
    from ..planner import PlannerSettings

DEFAULT_ESTIMATOR_MODEL = Path("data/estimator.joblib")
_MATH_FEATURES = tuple(sorted(_MATH_KEYWORDS))
_QUESTION_TYPES = get_args(QuestionType)


@runtime_checkable
class QueryEmbedder(Protocol):
    def embed_queries(self, queries: Sequence[str]) -> NDArray[np.float32]: ...


class RouteClassifier(Protocol):
    classes_: NDArray[np.str_]

    def predict_proba(self, features: NDArray[np.float32]) -> NDArray[np.float64]: ...


def route_features(
    features: Sequence[QueryFeatures], embeddings: NDArray[np.float32]
) -> NDArray[np.float32]:
    cheap = np.asarray(
        [
            [
                feature.length,
                feature.digit_count,
                feature.has_attachments,
                feature.has_arithmetic,
                feature.retrieval_hint,
                feature.high_stakes,
                *(word in feature.math_keywords for word in _MATH_FEATURES),
                *(feature.question_type == kind for kind in _QUESTION_TYPES),
                *(feature.modality == modality for modality in MODALITIES),
            ]
            for feature in features
        ],
        dtype=np.float32,
    )
    return np.concatenate((cheap, embeddings), axis=1)


@dataclass(frozen=True)
class FastEstimator(Estimator):
    classifier: RouteClassifier
    embedder: QueryEmbedder
    fallback: Estimator
    settings: PlannerSettings

    @classmethod
    def load(
        cls,
        embedder: QueryEmbedder,
        fallback: Estimator,
        settings: PlannerSettings,
        model_path: Path = DEFAULT_ESTIMATOR_MODEL,
    ) -> FastEstimator:
        try:
            classifier = joblib.load(model_path)
        except FileNotFoundError as error:
            raise ConfigError(
                f"Fast estimator model missing at {model_path}. Train it with bench.train_estimator"
            ) from error
        return cls(classifier, embedder, fallback, settings)

    def estimate(self, query: str, attachments: Sequence[str] = ()) -> EstimatorOutput:
        started = perf_counter()
        features = extract_features(query, attachments)
        matrix = route_features([features], self.embedder.embed_queries([query]))
        probabilities = self.classifier.predict_proba(matrix)[0]
        index = int(np.argmax(probabilities))
        route = str(self.classifier.classes_[index])
        merged = "needs_retrieval" in self.classifier.classes_
        if route not in (MERGED_ROUTES if merged else ROUTES):
            raise ConfigError(f"Fast estimator returned unknown route {route!r}")
        confidence = float(probabilities[index])
        record = CallRecord(
            "estimator",
            "logistic_regression",
            0,
            0,
            perf_counter() - started,
            0.0,
            retry_count=0,
            backoff_seconds=0.0,
        )
        if confidence < self.settings.fallback_threshold:
            estimate = self.fallback.estimate(query, attachments)
            return replace(
                estimate,
                records=[record, *estimate.records],
                route=cast(RouteClass, route),
                route_confidence=confidence,
                fallback_used=True,
                fallback_cost_usd=sum(
                    call.cost_usd for call in estimate.records if not call.cached
                ),
                merged_routes=merged,
            )

        difficulty = 0.0
        risk = "low"
        if route in ("rag_medium", "needs_retrieval"):
            difficulty, risk = self.settings.medium_min_difficulty, "medium"
        elif route == "hard_verify":
            difficulty = max(
                self.settings.medium_min_difficulty,
                self.settings.verifier_min_difficulty,
            )
            risk = "high"
        if merged and features.high_stakes:
            risk = "high"
        return EstimatorOutput(
            difficulty,
            risk,
            route != "direct_small",
            features.needs_tool,
            features.modality,
            f"Local classifier predicted {route}",
            [record],
            cast(RouteClass, route),
            confidence,
            merged_routes=merged,
        )
