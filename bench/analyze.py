import argparse
import csv
import json
from collections import Counter
from collections.abc import Iterable, Sequence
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
    "average_cost_usd",
    "median_cost_usd",
    "average_latency_s",
    "p95_latency_s",
    "total_tokens",
    "parse_failure_rate",
    "api_error_rate",
    "escalation_rate",
    "average_escalations",
    "stop_reason_counts",
    "estimator_overhead_share",
    "confidently_wrong",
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
    escalations = [len(row["escalations"]) for row in rows]
    statuses = Counter(row["run_status"] for row in rows)
    reasons = _stop_reasons(rows)
    estimator_cost = sum(row["estimator_cost_usd"] for row in rows)
    total_cost = sum(costs)
    count = len(rows)
    return {
        "system": system,
        "difficulty_label": difficulty,
        "count": count,
        "accuracy": mean(row["correct"] for row in rows),
        "average_cost_usd": mean(costs),
        "median_cost_usd": median(costs),
        "average_latency_s": mean(latencies),
        "p95_latency_s": quantiles(latencies, n=100, method="inclusive")[94]
        if count > 1
        else latencies[0],
        "total_tokens": sum(row["total_tokens"] for row in rows),
        "parse_failure_rate": statuses["parse_failed"] / count,
        "api_error_rate": statuses["api_error"] / count,
        "escalation_rate": sum(number > 0 for number in escalations) / count,
        "average_escalations": mean(escalations),
        "stop_reason_counts": json.dumps(reasons, sort_keys=True),
        "estimator_overhead_share": estimator_cost / total_cost
        if system == "neuroroute" and total_cost
        else None,
        "confidently_wrong": sum(
            row["confidence"] is not None
            and row["confidence"] >= 0.8
            and not row["correct"]
            for row in rows
        ),
    }


def _stop_reasons(rows: Iterable[dict[str, Any]]) -> Counter[str]:
    return Counter(row["stop_reason"] or "unknown" for row in rows)


def _calibration(
    rows: list[dict[str, Any]],
) -> list[tuple[str, int, float | None, float | None]]:
    buckets = []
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
                mean(row["correct"] for row in group) if group else None,
            )
        )
    return buckets


def _routing(
    rows: list[dict[str, Any]],
) -> list[tuple[str, str, str | None, float | None]]:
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
            if row["correct"]
        ]
        cheapest_cost, cheapest = min(correct) if correct else (None, None)
        if item["correct"]:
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
    calibration: dict[str, list[tuple[str, int, float | None, float | None]]],
    routing: list[tuple[str, str, str | None, float | None]],
) -> str:
    sections = [
        "# NeuroRoute benchmark\n\nTest split only. Rates and shares are fractions.",
        "## Raw logs\n\n" + _table(("Run ID", "SHA-256"), sources),
        "## Metrics\n\n"
        + _table(_METRICS, ([row[key] for key in _METRICS] for row in metrics)),
        "## Calibration\n\nBuckets include their lower bound. The final bucket also includes 1.0.",
    ]
    for system, buckets in calibration.items():
        sections.append(
            f"### {system}\n\n"
            + _table(("Confidence", "Count", "Mean confidence", "Accuracy"), buckets)
        )
    counts = Counter(outcome for _, outcome, _, _ in routing)
    sections.append(
        "## NeuroRoute routing\n\n"
        + _table(
            ("Outcome", "Count"),
            ((label, counts[key]) for key, label in _ROUTING_OUTCOMES.items()),
        )
    )
    sections.append(
        "### Cheapest correct baseline by item\n\n"
        + _table(
            (
                "Item ID",
                "NeuroRoute outcome",
                "Cheapest correct baseline",
                "Baseline cost USD",
            ),
            (
                (item_id, _ROUTING_OUTCOMES[key], baseline, cost)
                for item_id, key, baseline, cost in routing
            ),
        )
    )
    return "\n\n".join(sections) + "\n"


def _write_charts(
    output: Path,
    metrics: list[dict[str, Any]],
    calibration: dict[str, list[tuple[str, int, float | None, float | None]]],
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
    figure, axes = plot(
        "Cost versus accuracy", "Average cost per item (USD)", "Accuracy"
    )
    for row in overall:
        axes.scatter(row["average_cost_usd"], row["accuracy"], label=row["system"])
    axes.set_ylim(-0.05, 1.05)
    if overall:
        axes.legend()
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
    axes.plot([0, 1], [0, 1], "--", color="0.6", label="Perfect calibration")
    for system, buckets in calibration.items():
        points = [
            (confidence, accuracy)
            for _, count, confidence, accuracy in buckets
            if count
        ]
        if points:
            axes.plot(*zip(*points, strict=True), marker="o", label=system)
    axes.set(xlim=(0, 1), ylim=(0, 1))
    axes.legend()
    save(figure, "calibration_reliability")

    figure, axes = plot("NeuroRoute stop reasons", "Items", "Stop reason")
    ordered = sorted(reasons)
    axes.barh(ordered, [reasons[key] for key in ordered])
    save(figure, "neuroroute_stop_reasons")


def analyze(paths: Sequence[Path], output: Path = Path("results")) -> None:
    rows, sources = read_logs(paths)
    output.mkdir(parents=True, exist_ok=True)
    metrics = []
    calibration = {}
    for system in sorted({row["system"] for row in rows}):
        group = [row for row in rows if row["system"] == system]
        metrics.append(_metrics(system, "overall", group))
        calibration[system] = _calibration(group)
        for label in _DIFFICULTIES:
            subset = [row for row in group if row["difficulty_label"] == label]
            if subset:
                metrics.append(_metrics(system, label, subset))
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=_METRICS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(metrics)
    report = _report(sources, metrics, calibration, _routing(rows))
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
        help="Raw logs to use. Defaults to results/raw/*.jsonl.",
    )
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    paths = args.logs or sorted(Path("results/raw").glob("*.jsonl"))
    if not paths:
        parser.error("No raw benchmark logs found")
    analyze(paths, args.output)
    print(f"Wrote summaries and charts to {args.output} from {len(paths)} log(s)")


if __name__ == "__main__":
    main()
