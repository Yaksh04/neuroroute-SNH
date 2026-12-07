from collections import Counter, defaultdict
from math import isclose
from pathlib import Path
from statistics import mean
from textwrap import shorten
from typing import Any

from ._jsonl import read_rows
from .analyze import _BASELINES, _table

RAW_LOG = Path("results/raw/live-test-2026-12-06.jsonl")
REPORT = Path("results/diagnostics.md")
_BUDGET_STOPS = {"max_latency_s", "max_cost"}
Row = dict[str, Any]


def _mean(rows: list[Row], key: str) -> float | None:
    return mean(row[key] for row in rows) if rows else None


def _percent(value: float | None) -> str | None:
    return f"{value:.1%}" if value is not None else None


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def _stop_reason(row: Row) -> str:
    return row["stop_reason"] or "unknown"


def _large_errors(rows: list[Row]) -> str:
    counts = Counter()
    details = []
    for row in rows:
        if row["system"] != "always_large" or row["correct"]:
            continue
        answer = next(
            (node for node in reversed(row.get("nodes", [])) if node["node"] == "llm"),
            {},
        )
        finish = row.get("finish_reason", answer.get("finish_reason"))
        tokens = row.get("tokens_out", answer.get("tokens_out"))
        truncated = row.get(
            "truncated_by_max_tokens", answer.get("truncated_by_max_tokens")
        )
        if truncated is None and finish is not None:
            truncated = finish == "length"

        if truncated:
            counts["truncated"] += 1
        elif finish == "stop":
            counts["completed"] += 1
        elif finish is not None:
            counts["other"] += 1
        else:
            counts["unknown"] += 1
        details.append(
            (
                row["item_id"],
                row["difficulty_label"],
                row["run_status"],
                _stop_reason(row),
                finish,
                tokens,
                {True: "yes", False: "no", None: "unknown"}[truncated],
                shorten(row["prediction"], width=90, placeholder="…") or None,
            )
        )

    summary = _table(
        ("Generation outcome", "Incorrect rows"),
        (
            ("Confirmed max-token truncation", counts["truncated"]),
            ("Confirmed normal finish, wrong answer", counts["completed"]),
            ("Other recorded finish reason", counts["other"]),
            ("Generation finish unavailable", counts["unknown"]),
            ("Total", len(details)),
        ),
    )
    table = _table(
        (
            "Item ID",
            "Difficulty",
            "Run status",
            "Run stop reason",
            "Finish reason",
            "Output tokens",
            "Truncated by max_tokens",
            "Prediction preview",
        ),
        details,
    )
    return (
        "## Always-large incorrect responses\n\n"
        "A dash indicates unavailable information. Run stop reasons describe the system run. "
        "Provider finish reasons identify how generation ended.\n\n"
        f"{summary}\n\n{table}"
    )


def _neuroroute_stops(groups: dict[str, list[Row]]) -> str:
    reasons = sorted({_stop_reason(row) for row in groups["overall"]})
    details = []
    budgets = []
    for label, group in groups.items():
        counts = Counter((_stop_reason(row), row["correct"]) for row in group)
        for reason in reasons:
            right = counts[reason, True]
            wrong = counts[reason, False]
            details.append((label, reason, right + wrong, right, wrong))
        latency = counts["max_latency_s", False]
        cost = counts["max_cost", False]
        budgets.append((label, latency, cost, latency + cost))
    stops = _table(
        ("Difficulty", "Stop reason", "Items", "Correct", "Incorrect"), details
    )
    stops_by_budget = _table(
        ("Difficulty", "Latency", "Cost", "Either budget"), budgets
    )
    return f"## NeuroRoute stop reasons\n\n{stops}\n\n### Incorrect items with budget stops\n\n{stops_by_budget}"


def _system_metrics(rows: list[Row]) -> str:
    groups = defaultdict(list)
    for row in rows:
        groups[row["system"], row["difficulty_label"]].append(row)
    details = [
        (
            system,
            label,
            len(group),
            _percent(_mean(group, "correct")),
            _mean(group, "total_cost_usd"),
            _mean(group, "total_latency_s"),
            sum(row["run_status"] == "parse_failed" for row in group),
            sum(_stop_reason(row) in _BUDGET_STOPS for row in group),
        )
        for (system, label), group in sorted(groups.items())
    ]
    table = _table(
        (
            "System",
            "Difficulty",
            "Items",
            "Accuracy",
            "Mean cost (USD)",
            "Mean latency (s)",
            "Parse failures",
            "Latency or cost stops",
        ),
        details,
    )
    return f"## Per-difficulty system metrics\n\n{table}"


def _estimator_overhead(groups: dict[str, list[Row]]) -> str:
    details = []
    for label, group in groups.items():
        cost = sum(row["estimator_cost_usd"] for row in group)
        latency = sum(row["estimator_latency_s"] for row in group)
        cost_share = _ratio(cost, sum(row["total_cost_usd"] for row in group))
        latency_share = _ratio(latency, sum(row["total_latency_s"] for row in group))
        details.append(
            (
                label,
                len(group),
                cost,
                _percent(cost_share),
                latency,
                _percent(latency_share),
            )
        )
    table = _table(
        (
            "Difficulty",
            "Items",
            "Estimator cost (USD)",
            "Share of cost",
            "Estimator latency (s)",
            "Share of latency",
        ),
        details,
    )
    return f"## NeuroRoute estimator overhead\n\n{table}"


def _oracle(rows: list[Row]) -> str:
    items = {row["item_id"] for row in rows}
    candidates = defaultdict(list)
    fixed = []
    for row in rows:
        system = row["system"]
        if system == "fixed_pipeline":
            fixed.append(row)
        if system in _BASELINES and row["correct"]:
            candidates[row["item_id"]].append((row["total_cost_usd"], system))
    selections = [min(options) for options in candidates.values()]
    counts = Counter(system for _, system in selections)
    oracle_cost = sum(cost for cost, _ in selections)
    metrics = _table(
        ("System", "Items evaluated", "Correct", "Accuracy", "Mean cost (USD)"),
        (
            (
                "Oracle",
                len(items),
                len(selections),
                _percent(_ratio(len(selections), len(items))),
                _ratio(oracle_cost, len(items)),
            ),
            (
                "Fixed pipeline",
                len(fixed),
                sum(row["correct"] for row in fixed),
                _percent(_mean(fixed, "correct")),
                _mean(fixed, "total_cost_usd"),
            ),
        ),
    )
    choices = _table(
        ("Baseline", "Items chosen"),
        (
            *((system, counts[system]) for system in _BASELINES),
            ("No baseline correct", len(items) - len(selections)),
        ),
    )
    mean_answered_cost = (
        f"{oracle_cost / len(selections):.6g} USD" if selections else "unavailable"
    )
    return (
        "## Oracle router\n\n"
        "For each item, the oracle chooses the cheapest correct baseline. Equal costs are resolved by system name. "
        "The all-item mean assigns zero cost when the oracle abstains because every baseline missed.\n\n"
        f"{metrics}\n\n"
        f"The oracle's mean cost on answerable items was {mean_answered_cost}.\n\n{choices}"
    )


def _retry_latency(rows: list[Row]) -> str:
    groups = {"With retries": [], "Without retries": [], "Retry count unavailable": []}
    reconciled = 0
    for row in rows:
        retries = row.get("retry_count")
        if isinstance(retries, int) and not isinstance(retries, bool) and retries >= 0:
            groups["With retries" if retries else "Without retries"].append(row)
        else:
            groups["Retry count unavailable"].append(row)
        if "nodes" in row and "estimator_latency_s" in row:
            measured = row["estimator_latency_s"] + sum(
                node["latency_s"] for node in row["nodes"]
            )
            reconciled += isclose(row["total_latency_s"], measured, abs_tol=1e-9)

    known = len(rows) - len(groups["Retry count unavailable"])
    table = _table(
        ("Provider retry evidence", "Rows", "Mean recorded latency (s)"),
        (
            (
                label,
                len(group) if known or label == "Retry count unavailable" else None,
                _mean(group, "total_latency_s"),
            )
            for label, group in groups.items()
        ),
    )
    return (
        "## Retries and latency\n\n"
        f"Provider retry counts are recorded for {known} of {len(rows)} rows. "
        "The first two groups count rows with explicit retry telemetry.\n\n"
        f"{table}\n\n"
        f"Recorded latency agrees with the sum of estimator and node latency for {reconciled} of {len(rows)} rows. "
        "The log has no separate backoff or inter-item sleep timings, so their inclusion cannot be determined. "
        "The node attempt index and escalation steps identify orchestration attempts."
    )


def diagnose(source: Path = RAW_LOG, output: Path = REPORT) -> None:
    rows = list(read_rows(source))
    groups: dict[str, list[Row]] = {"overall": []}
    for row in rows:
        if row["system"] == "neuroroute":
            groups["overall"].append(row)
            groups.setdefault(row["difficulty_label"], []).append(row)
    sections = [
        f"# NeuroRoute live benchmark diagnostics\n\nSource `{source.as_posix()}` ({len(rows)} rows).",
        _large_errors(rows),
        _neuroroute_stops(groups),
        _system_metrics(rows),
        _estimator_overhead(groups),
        _oracle(rows),
        _retry_latency(rows),
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n\n".join(sections) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    diagnose()
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
