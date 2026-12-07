import argparse
import csv
import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from hashlib import sha256
from math import isclose
from pathlib import Path
from statistics import mean, median, quantiles
from typing import Any

from ._jsonl import parse_row

_DIFFICULTIES = ("easy", "moderate", "hard")
_BASELINES = ("always_small", "always_large", "fixed_pipeline")
_CONFIDENCE_BUCKETS = ((0.0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.0))
_METRICS = (
    "system",
    "difficulty_label",
    "count",
    "accuracy",
    "rescored_accuracy",
    "average_cost_usd",
    "median_cost_usd",
    "average_latency_s",
    "p95_latency_s",
    "average_latency_excl_backoff_s",
    "p95_latency_excl_backoff_s",
    "total_tokens",
    "parse_failure_rate",
    "api_error_rate",
    "escalation_rate",
    "average_escalations",
    "stop_reason_counts",
    "estimator_overhead_share",
    "confidently_wrong",
    "rescored_confidently_wrong",
)
_ROUTING_OUTCOMES = {
    "correct_cheaper": "Correct and cheaper than fixed pipeline",
    "correct_more_expensive": "Correct and more expensive than fixed pipeline",
    "correct_equal_cost": "Correct at the same cost as fixed pipeline",
    "correct_missing_fixed": "Correct with no fixed pipeline run to compare",
    "under_routed": "Incorrect while at least one baseline was correct",
    "all_wrong": "Incorrect and all baselines were incorrect",
    "incomplete_baselines": "Incorrect with incomplete baseline coverage and no correct baseline observed",
}
CalibrationBucket = tuple[str, int, float | None, float | None, float | None]
RoutingOutcome = tuple[str, str, str | None, float | None]


def _original_correct(row: dict[str, Any]) -> bool:
    original = row.get("original_correct")
    return row["correct"] if original is None else original


def _has_rescores(rows: list[dict[str, Any]]) -> bool:
    return any(row.get("original_correct") is not None for row in rows)


def read_logs(
    paths: Sequence[Path],
) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    latest = {}
    sources = []
    for path in sorted(set(paths)):
        payload = path.read_bytes()
        sources.append((path.stem, sha256(payload).hexdigest()))
        lines = payload.splitlines(keepends=True)
        for index, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                row = parse_row(line, f"{path}:{index}")
            except ValueError:
                if index == len(lines) and not line.endswith(b"\n"):
                    break  # A benchmark process was interrupted during its final append.
                raise
            if row["split"] != "test":
                continue
            key = (row["system"], row["item_id"])
            if key not in latest or row["timestamp"] >= latest[key]["timestamp"]:
                latest[key] = row
    return [latest[key] for key in sorted(latest)], sources


def _metrics(
    system: str, difficulty: str, rows: list[dict[str, Any]]
) -> dict[str, Any]:
    costs = [row["total_cost_usd"] for row in rows]
    latencies = [row["total_latency_s"] for row in rows]
    adjusted_latencies = [
        latency
        for row in rows
        if (latency := row.get("latency_excl_backoff_s")) is not None
    ]
    escalations = [len(row["escalations"]) for row in rows]
    statuses = Counter(row["run_status"] for row in rows)
    reasons = _stop_reasons(rows)
    estimator_cost = sum(row["estimator_cost_usd"] for row in rows)
    total_cost = sum(costs)
    count = len(rows)
    rescored = _has_rescores(rows)
    high_confidence = [
        row
        for row in rows
        if row["confidence"] is not None and row["confidence"] >= 0.8
    ]
    return {
        "system": system,
        "difficulty_label": difficulty,
        "count": count,
        "accuracy": mean(_original_correct(row) for row in rows),
        "rescored_accuracy": mean(row["correct"] for row in rows) if rescored else None,
        "average_cost_usd": mean(costs),
        "median_cost_usd": median(costs),
        "average_latency_s": mean(latencies),
        "p95_latency_s": _p95(latencies),
        "average_latency_excl_backoff_s": mean(adjusted_latencies)
        if adjusted_latencies
        else None,
        "p95_latency_excl_backoff_s": _p95(adjusted_latencies),
        "total_tokens": sum(row["total_tokens"] for row in rows),
        "parse_failure_rate": statuses["parse_failed"] / count,
        "api_error_rate": statuses["api_error"] / count,
        "escalation_rate": sum(number > 0 for number in escalations) / count,
        "average_escalations": mean(escalations),
        "stop_reason_counts": json.dumps(reasons, sort_keys=True),
        "estimator_overhead_share": estimator_cost / total_cost
        if system == "neuroroute" and total_cost
        else None,
        "confidently_wrong": sum(not _original_correct(row) for row in high_confidence),
        "rescored_confidently_wrong": sum(not row["correct"] for row in high_confidence)
        if rescored
        else None,
    }


def _p95(values: list[float]) -> float | None:
    if len(values) > 1:
        return quantiles(values, n=100, method="inclusive")[94]
    return values[0] if values else None


def _stop_reasons(rows: Iterable[dict[str, Any]]) -> Counter[str]:
    return Counter(row["stop_reason"] or "unknown" for row in rows)


def _calibration(
    rows: list[dict[str, Any]],
) -> list[CalibrationBucket]:
    buckets = []
    rescored = _has_rescores(rows)
    for low, high in _CONFIDENCE_BUCKETS:
        group = [
            row
            for row in rows
            if row["confidence"] is not None
            and low <= row["confidence"]
            and (row["confidence"] < high or row["confidence"] == high == 1.0)
        ]
        buckets.append(
            (
                f"{low:g}–{high:g}",
                len(group),
                mean(row["confidence"] for row in group) if group else None,
                mean(_original_correct(row) for row in group) if group else None,
                mean(row["correct"] for row in group) if group and rescored else None,
            )
        )
    return buckets


def _routing(
    rows: list[dict[str, Any]],
    *,
    rescored: bool = False,
) -> list[RoutingOutcome]:
    by_pair = {(row["system"], row["item_id"]): row for row in rows}
    outcomes = []
    for item in (row for row in rows if row["system"] == "neuroroute"):
        item_id = item["item_id"]
        baselines = {
            name: by_pair[name, item_id]
            for name in _BASELINES
            if (name, item_id) in by_pair
        }
        correct = [
            (row["total_cost_usd"], name)
            for name, row in baselines.items()
            if (row["correct"] if rescored else _original_correct(row))
        ]
        cheapest_cost, cheapest = min(correct) if correct else (None, None)
        item_correct = item["correct"] if rescored else _original_correct(item)
        if item_correct:
            outcome = _correct_routing(item, baselines.get("fixed_pipeline"))
        elif correct:
            outcome = "under_routed"
        elif len(baselines) == len(_BASELINES):
            outcome = "all_wrong"
        else:
            outcome = "incomplete_baselines"
        outcomes.append((item_id, outcome, cheapest, cheapest_cost))
    return outcomes


def _correct_routing(item: dict[str, Any], fixed: dict[str, Any] | None) -> str:
    if fixed is None:
        return "correct_missing_fixed"
    cost, fixed_cost = item["total_cost_usd"], fixed["total_cost_usd"]
    if isclose(cost, fixed_cost, rel_tol=1e-12, abs_tol=1e-12):
        return "correct_equal_cost"
    return "correct_cheaper" if cost < fixed_cost else "correct_more_expensive"


def _cell(value: object) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(headers: Iterable[str], rows: Iterable[Iterable[object]]) -> str:
    labels = tuple(headers)
    grid = [labels, ("---",) * len(labels), *rows]
    return "\n".join(
        "| " + " | ".join(_cell(value) for value in row) + " |" for row in grid
    )


def _report(
    sources: list[tuple[str, str]],
    metrics: list[dict[str, Any]],
    calibration: dict[str, list[CalibrationBucket]],
    routing: list[RoutingOutcome],
    rescored_routing: list[RoutingOutcome] | None,
) -> str:
    sections = [
        "# NeuroRoute benchmark\n\nTest split only. Rates and shares are fractions.",
        "## Raw logs\n\n" + _table(("Run ID", "SHA-256"), sources),
        "## Metrics\n\n"
        "Original accuracy uses the recorded pre-rescore outcomes. Rescored metrics use the updated outcomes where available. "
        "Adjusted latency metrics use rows with a recorded backoff-adjusted value.\n\n"
        + _metrics_table(metrics),
        "## Calibration\n\nBuckets include their lower bound. The final bucket also includes 1.0.",
    ]
    for system, buckets in calibration.items():
        sections.append(
            f"### {system}\n\n"
            + _table(
                (
                    "Confidence",
                    "Count",
                    "Mean confidence",
                    "Original accuracy",
                    "Rescored accuracy",
                ),
                buckets,
            )
        )
    sections.extend(_routing_report(routing, rescored_routing))
    return "\n\n".join(sections) + "\n"


def _routing_report(
    routing: list[RoutingOutcome],
    rescored_routing: list[RoutingOutcome] | None,
) -> list[str]:
    counts = Counter(outcome for _, outcome, _, _ in routing)
    rescored_counts = Counter(outcome for _, outcome, _, _ in rescored_routing or [])
    comparisons = {
        item_id: (_ROUTING_OUTCOMES[outcome], baseline, cost)
        for item_id, outcome, baseline, cost in rescored_routing or []
    }
    return [
        "## NeuroRoute routing\n\n"
        + _table(
            ("Outcome", "Original count", "Rescored count"),
            (
                (
                    label,
                    counts[key],
                    rescored_counts[key] if rescored_routing is not None else None,
                )
                for key, label in _ROUTING_OUTCOMES.items()
            ),
        ),
        "### Cheapest correct baseline by item\n\n"
        + _table(
            (
                "Item ID",
                "Original outcome",
                "Original baseline",
                "Original cost USD",
                "Rescored outcome",
                "Rescored baseline",
                "Rescored cost USD",
            ),
            (
                (
                    item_id,
                    _ROUTING_OUTCOMES[key],
                    baseline,
                    cost,
                    *comparisons.get(item_id, (None, None, None)),
                )
                for item_id, key, baseline, cost in routing
            ),
        ),
    ]


def _write_charts(
    output: Path,
    metrics: list[dict[str, Any]],
    calibration: dict[str, list[CalibrationBucket]],
    reasons: Counter[str],
) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    def plot(title: str, x: str, y: str):
        figure = Figure(figsize=(7.5, 4.5), layout="constrained")
        FigureCanvasAgg(figure)
        axes = figure.subplots()
        axes.set(title=title, xlabel=x, ylabel=y)
        return figure, axes

    def save(figure: Figure, name: str) -> None:
        figure.savefig(
            output / f"{name}.png", dpi=130, metadata={"Software": "NeuroRoute"}
        )

    overall = [row for row in metrics if row["difficulty_label"] == "overall"]
    rescored = any(row["rescored_accuracy"] is not None for row in overall)
    figure, axes = plot(
        "Cost versus accuracy", "Average cost per item (USD)", "Accuracy"
    )
    for index, row in enumerate(overall):
        cost = row["average_cost_usd"]
        color = f"C{index}"
        axes.scatter(
            cost,
            row["accuracy"],
            label=row["system"],
            facecolors="none" if rescored else color,
            edgecolors=color,
        )
        if row["rescored_accuracy"] is not None:
            axes.scatter(cost, row["rescored_accuracy"], color=color, marker="x")
    axes.set_ylim(-0.05, 1.05)
    if overall:
        axes.legend(title="Circle for original, × for rescored" if rescored else None)
    save(figure, "cost_vs_accuracy")

    figure, axes = plot(
        "Latency by difficulty", "Difficulty", "Average latency (seconds)"
    )
    width = 0.8 / max(len(overall), 1)
    by_group = {(row["system"], row["difficulty_label"]): row for row in metrics}
    for index, row in enumerate(overall):
        system = row["system"]
        groups = [
            (i, by_group[system, label])
            for i, label in enumerate(_DIFFICULTIES)
            if (system, label) in by_group
        ]
        axes.bar(
            [i - 0.4 + (index + 0.5) * width for i, _ in groups],
            [group["average_latency_s"] for _, group in groups],
            width=width,
            label=system,
        )
    axes.set_xticks(range(len(_DIFFICULTIES)), _DIFFICULTIES)
    if overall:
        axes.legend()
    save(figure, "latency_by_difficulty")

    figure, axes = plot(
        "Confidence calibration", "Mean confidence", "Observed accuracy"
    )
    axes.plot(
        [0, 1],
        [0, 1],
        ":" if rescored else "--",
        color="0.6",
        label="Perfect calibration",
    )
    for index, (system, buckets) in enumerate(calibration.items()):
        color = f"C{index}"
        points = [
            (confidence, accuracy)
            for _, count, confidence, accuracy, _ in buckets
            if count
        ]
        if points:
            axes.plot(*zip(*points, strict=True), marker="o", label=system, color=color)
        comparison = [
            (confidence, accuracy)
            for _, _, confidence, _, accuracy in buckets
            if accuracy is not None
        ]
        if comparison:
            axes.plot(
                *zip(*comparison, strict=True), linestyle="--", marker="x", color=color
            )
    axes.set(xlim=(0, 1), ylim=(0, 1))
    axes.legend(title="Solid for original, dashed for rescored" if rescored else None)
    save(figure, "calibration_reliability")

    figure, axes = plot("NeuroRoute stop reasons", "Items", "Stop reason")
    ordered = sorted(reasons)
    axes.barh(ordered, [reasons[key] for key in ordered])
    save(figure, "neuroroute_stop_reasons")


def _metric_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metrics = []
    for system in sorted({row["system"] for row in rows}):
        group = [row for row in rows if row["system"] == system]
        metrics.append(_metrics(system, "overall", group))
        for label in _DIFFICULTIES:
            subset = [row for row in group if row["difficulty_label"] == label]
            if subset:
                metrics.append(_metrics(system, label, subset))
    return metrics


def _metrics_table(metrics: list[dict[str, Any]]) -> str:
    headers = (
        f"original_{key}" if key in {"accuracy", "confidently_wrong"} else key
        for key in _METRICS
    )
    return _table(headers, ([row[key] for key in _METRICS] for row in metrics))


def _sensitivity_report(
    rows: list[dict[str, Any]], exclusions: Mapping[str, str]
) -> str:
    counts = Counter(row["item_id"] for row in rows)
    items = _table(
        ("Item ID", "Test rows excluded", "Reason"),
        ((item_id, counts[item_id], reason) for item_id, reason in exclusions.items()),
    )
    remaining = [row for row in rows if row["item_id"] not in exclusions]
    sensitivity = (
        _metrics_table(_metric_rows(remaining))
        if remaining
        else "No test rows remain after exclusions."
    )
    return f"\n## Sensitivity analysis\n\n### Excluded items\n\n{items}\n\n### Metrics without excluded items\n\n{sensitivity}\n"


def analyze(
    paths: Sequence[Path],
    output: Path = Path("results"),
    *,
    exclusions: Mapping[str, str] | None = None,
) -> None:
    rows, sources = read_logs(paths)
    output.mkdir(parents=True, exist_ok=True)
    metrics = _metric_rows(rows)
    calibration = {
        system: _calibration([row for row in rows if row["system"] == system])
        for system in sorted({row["system"] for row in rows})
    }
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=_METRICS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(metrics)
    rescored_routing = _routing(rows, rescored=True) if _has_rescores(rows) else None
    report = _report(sources, metrics, calibration, _routing(rows), rescored_routing)
    if exclusions:
        report += _sensitivity_report(rows, exclusions)
    (output / "summary.md").write_text(report, encoding="utf-8", newline="\n")
    _write_charts(
        output,
        metrics,
        calibration,
        _stop_reasons(row for row in rows if row["system"] == "neuroroute"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate benchmark summaries and charts from raw JSONL logs."
    )
    parser.add_argument(
        "logs",
        nargs="*",
        type=Path,
        help="Raw logs to use. Defaults to original logs in results/raw/.",
    )
    parser.add_argument(
        "--log-file",
        action="append",
        type=Path,
        help="Select a raw or rescored log explicitly. Repeatable.",
    )
    parser.add_argument(
        "--exclude-items",
        help="Comma-separated item IDs to omit from the sensitivity table.",
    )
    parser.add_argument(
        "--exclude-reason",
        action="append",
        default=[],
        metavar="ID=REASON",
        help="Document why a sensitivity item was excluded. Repeatable.",
    )
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.log_file and args.logs:
        parser.error("Use either --log-file or positional logs")
    paths = (
        args.log_file
        or args.logs
        or sorted(
            path
            for path in Path("results/raw").glob("*.jsonl")
            if not path.name.endswith(".rescored.jsonl")
        )
    )
    if not paths:
        parser.error("No raw benchmark logs found")
    exclusions = {
        item_id.strip(): "Requested via --exclude-items"
        for item_id in (args.exclude_items or "").split(",")
        if item_id.strip()
    }
    for entry in args.exclude_reason:
        item_id, _, reason = entry.partition("=")
        if item_id.strip() not in exclusions or not reason.strip():
            parser.error(
                "--exclude-reason requires ID=REASON for an item in --exclude-items"
            )
        exclusions[item_id.strip()] = reason.strip()
    analyze(paths, args.output, exclusions=exclusions)
    print(f"Wrote summaries and charts to {args.output} from {len(paths)} log(s)")


if __name__ == "__main__":
    main()
