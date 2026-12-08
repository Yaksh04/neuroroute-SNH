import argparse
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from neuroroute.estimator.base import MERGED_ROUTES, ROUTES, RouteClass
from neuroroute.estimator.fast import (
    DEFAULT_ESTIMATOR_MODEL,
    QueryEmbedder,
    route_features,
)
from neuroroute.estimator.features import extract_features
from neuroroute.planner import load_settings
from neuroroute.retriever import Retriever

from ._jsonl import read_rows
from .analyze import _table
from .build_route_labels import ROUTE_LABELS, RouteLabel

_SOURCES = ("arc_easy", "squad", "gsm8k")
_FOLDS = 5
_TARGET_ACCEPTED_ACCURACY = 0.9
_REPORT = Path("results/estimator_report.md")


@dataclass(frozen=True)
class _Predictions:
    routes: NDArray[np.str_]
    confidence: NDArray[np.float64]
    majority: NDArray[np.str_]
    majority_only_folds: int = 0


def _features(rows: list[RouteLabel], embedder: QueryEmbedder) -> NDArray[np.float32]:
    questions = [row.question for row in rows]
    return route_features(
        [extract_features(question) for question in questions],
        embedder.embed_queries(questions),
    )


def _fit(features: NDArray[np.float32], labels: NDArray[np.str_]) -> Pipeline:
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(
        features, labels
    )


def _predict(
    model: Pipeline, features: NDArray[np.float32]
) -> tuple[NDArray[np.str_], NDArray[np.float64]]:
    probabilities = model.predict_proba(features)
    winners = probabilities.argmax(axis=1)
    return model.classes_[winners], probabilities[np.arange(len(features)), winners]


def _cross_validate(
    features: NDArray[np.float32], labels: NDArray[np.str_], seed: int
) -> _Predictions:
    counts = Counter(labels)
    options = {"n_splits": _FOLDS, "shuffle": True, "random_state": seed}
    splitter = (
        StratifiedKFold(**options)
        if min(counts.values()) >= _FOLDS
        else KFold(**options)
    )
    predicted = np.empty_like(labels)
    confidence = np.empty(len(labels))
    majority = np.empty_like(labels)
    majority_only_folds = 0
    for training, validation in splitter.split(features, labels):
        majority[validation] = _majority_class(labels[training])
        if len(set(labels[training])) < 2:
            predicted[validation] = majority[validation]
            confidence[validation] = 0.0
            majority_only_folds += 1
            continue
        model = _fit(features[training], labels[training])
        predicted[validation], confidence[validation] = _predict(
            model, features[validation]
        )
    return _Predictions(predicted, confidence, majority, majority_only_folds)


def _majority_class(labels: NDArray[np.str_]) -> str:
    counts = Counter(labels)
    return str(min(counts, key=lambda route: (-counts[route], route)))


def _fallback_threshold(
    confidence: NDArray[np.float64], correct: NDArray[np.bool_]
) -> float:
    """Use the most CV coverage that reaches the accepted-route accuracy target."""
    for threshold in np.unique(np.r_[0.0, confidence]):
        accepted = confidence >= threshold
        if accepted.any() and correct[accepted].mean() >= _TARGET_ACCEPTED_ACCURACY:
            return float(threshold)
    return 1.0


def _report(
    title: str,
    rows: list[RouteLabel],
    predictions: _Predictions,
    threshold: float,
    routes: tuple[RouteClass, ...],
) -> str:
    labels = np.asarray([row.route for row in rows])
    correct = labels == predictions.routes
    sources = np.asarray([row.source for row in rows])
    fallback = predictions.confidence < threshold
    binary_gold = labels != "direct_small"
    binary_predicted = predictions.routes != "direct_small"
    binary_accuracy = (binary_gold == binary_predicted).mean()
    precision = precision_score(binary_gold, binary_predicted, zero_division=0)
    recall = recall_score(binary_gold, binary_predicted, zero_division=0)
    matrix = confusion_matrix(labels, predictions.routes, labels=list(routes))
    confusion = _table(
        ("Actual / predicted", *routes),
        ((route, *counts) for route, counts in zip(routes, matrix, strict=True)),
    )
    per_source = []
    for source in sorted(set(sources)):
        selected = sources == source
        per_source.append(
            (
                source,
                int(selected.sum()),
                f"{correct[selected].mean():.1%}",
                f"{fallback[selected].mean():.1%}",
            )
        )
    return "\n\n".join(
        (
            f"### {title} accuracy: {correct.mean():.1%} ({correct.sum()}/{len(rows)})",
            f"Majority-class baseline accuracy {(labels == predictions.majority).mean():.1%}.",
            _table(
                (
                    "Binary retrieval accuracy",
                    "Retrieval precision",
                    "Retrieval recall",
                ),
                [(f"{binary_accuracy:.1%}", f"{precision:.1%}", f"{recall:.1%}")],
            ),
            confusion,
            _table(
                ("Source", "Items", "Accuracy", "Prompted fallback rate"), per_source
            ),
        )
    )


def _save(model: Pipeline, threshold: float, output: Path, settings_path: Path) -> None:
    settings = settings_path.read_text(encoding="utf-8-sig")
    updated, count = re.subn(
        r"(?m)^(fallback_threshold\s*:[ \t]*)[^ \t#\r\n]+",
        rf"\g<1>{threshold}",
        settings,
    )
    if not count:
        updated = settings.rstrip() + f"\nfallback_threshold: {threshold}\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        model_path = Path(staging) / output.name
        joblib.dump(model, model_path)
        model_path.replace(output)
    settings_path.write_text(updated, encoding="utf-8", newline="\n")


def train_estimator(
    rows: list[RouteLabel],
    embedder: QueryEmbedder,
    settings_path: Path,
    output: Path,
    *,
    holdout_source: str | None = None,
) -> float:
    model, threshold, report = _evaluate(
        rows, embedder, load_settings(settings_path).benchmark_seed or 0, holdout_source
    )
    print(report)
    _save(model, threshold, output, settings_path)
    print(f"Wrote {output} and updated fallback_threshold in {settings_path}")
    return threshold


def _evaluate(
    rows: list[RouteLabel],
    embedder: QueryEmbedder,
    seed: int,
    holdout_source: str | None,
) -> tuple[Pipeline, float, str]:
    if any(row.split != "train" for row in rows):
        raise ValueError(
            "Estimator training and holdout analysis accept train items only"
        )
    routes = (
        MERGED_ROUTES if any(row.route == "needs_retrieval" for row in rows) else ROUTES
    )
    if any(row.route not in routes for row in rows):
        raise ValueError("Route labels must use either the original or merged classes")
    if len({row.item_id for row in rows}) != len(rows):
        raise ValueError("Route labels must contain one row per item")
    heldout = [row for row in rows if row.source == holdout_source]
    if holdout_source is not None and not heldout:
        raise ValueError(f"No train labels for held-out source {holdout_source!r}")
    training = [row for row in rows if row.source != holdout_source]
    if len(training) < _FOLDS or len({row.route for row in training}) < 2:
        raise ValueError(
            "Five-fold CV needs at least five training items and two route classes"
        )
    labels = np.asarray([row.route for row in training])
    features = _features(training, embedder)
    predictions = _cross_validate(features, labels, seed)
    threshold = _fallback_threshold(
        predictions.confidence, predictions.routes == labels
    )
    report = [
        _report("Five-fold CV", training, predictions, threshold, routes),
        f"CV fallback threshold {threshold:.4f}, fallback rate {(predictions.confidence < threshold).mean():.1%}",
    ]
    if predictions.majority_only_folds:
        report.append(
            f"Single-class CV folds {predictions.majority_only_folds}. These folds use the training majority prediction with confidence 0."
        )

    model = _fit(features, labels)
    if heldout:
        predicted, confidence = _predict(model, _features(heldout, embedder))
        majority = np.full_like(predicted, _majority_class(labels))
        report.append(
            _report(
                f"Held-out {holdout_source}",
                heldout,
                _Predictions(predicted, confidence, majority),
                threshold,
                routes,
            )
        )
    return model, threshold, "\n\n".join(report)


def write_holdout_report(
    rows: list[RouteLabel],
    embedder: QueryEmbedder,
    seed: int,
    sources: list[str],
    labels_path: Path,
    output: Path,
) -> None:
    sections = [
        "# Estimator source holdouts",
        (
            f"Labels from `{labels_path.as_posix()}`. CV majority predictions use each fold's training labels. "
            "Each held-out evaluation fits its classifier, majority baseline, and fallback threshold on the other sources. "
            "Precision and recall use zero when their denominator is zero."
        ),
    ]
    for source in sources:
        _, _, report = _evaluate(rows, embedder, seed, source)
        sections.extend((f"## Hold out {source}", report))
    report = "\n\n".join(sections) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8", newline="\n")
    print(report, end="")
    print(f"Wrote {output}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the local route classifier using train-only labels."
    )
    parser.add_argument("--labels", type=Path, default=ROUTE_LABELS)
    parser.add_argument("--settings", type=Path, default=Path("config/settings.yaml"))
    parser.add_argument("--output", type=Path, default=DEFAULT_ESTIMATOR_MODEL)
    parser.add_argument(
        "--holdout-source",
        choices=_SOURCES,
        action="append",
        default=[],
        help="Repeat to compare multiple holdouts in a report-only run",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=_REPORT,
        help="Output for a multi-source holdout report",
    )
    args = parser.parse_args()
    try:
        rows = [RouteLabel(**row) for row in read_rows(args.labels)]
        if any(row.split != "train" for row in rows):
            raise ValueError(
                "Estimator training and holdout analysis accept train items only"
            )
        embedder = Retriever.load()
        sources = list(dict.fromkeys(args.holdout_source))
        if len(sources) > 1:
            write_holdout_report(
                rows,
                embedder,
                load_settings(args.settings).benchmark_seed or 0,
                sources,
                args.labels,
                args.report,
            )
        else:
            train_estimator(
                rows,
                embedder,
                args.settings,
                args.output,
                holdout_source=sources[0] if sources else None,
            )
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
