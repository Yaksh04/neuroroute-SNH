from collections import Counter
from pathlib import Path
from typing import Any

from ._jsonl import read_rows
from .analyze import _BASELINES, _table

RAW_LOG = Path("results/raw/live-test-2026-12-06.jsonl")
REPORT = Path("results/route_diagnostics.md")
Row = dict[str, Any]
_ITEM_COLUMNS = (
    "Item ID",
    "Difficulty",
    "Result",
    "Estimated difficulty",
    "Risk",
    "Needs retrieval",
    "Needs tool",
    "Planned nodes",
    "Executed nodes",
    "Escalations (failure)",
    "Stop reason",
    "Prediction",
    "Gold",
    "Estimator latency (s)",
    "Total latency (s)",
    "Cheapest correct baseline",
)


def _cheapest_correct(rows: list[Row]) -> dict[str, str]:
    ordered = sorted(
        (row for row in rows if row["system"] in _BASELINES and row["correct"]),
        key=lambda row: (row["total_cost_usd"], row["system"]),
    )
    cheapest: dict[str, str] = {}
    for row in ordered:
        cheapest.setdefault(row["item_id"], row["system"])
    return cheapest


def _planned_nodes(plans: list[Row]) -> str | None:
    attempts = []
    for index, plan in enumerate(plans, start=1):
        labels = []
        for node in plan["nodes"]:
            tier = node["params"].get("tier")
            labels.append(f"{node['id']} ({tier})" if tier is not None else node["id"])
        attempts.append(f"{index}. {', '.join(labels) or 'none'}")
    return " / ".join(attempts) or None


def _item_details(row: Row, cheapest: dict[str, str]) -> tuple[object, ...]:
    estimate = row.get("estimate") or {}
    nodes = row.get("nodes")
    escalations = row.get("escalations")
    executed = None
    if nodes is not None:
        executed = ", ".join(node["node"] for node in nodes) or "none"
    steps = None
    if escalations is not None:
        steps = (
            ", ".join(
                f"{step['rung']} ({step.get('failure_reason') or '—'})"
                for step in escalations
            )
            or "none"
        )
    return (
        row["item_id"],
        row["difficulty_label"],
        "correct" if row["correct"] else "incorrect",
        estimate.get("difficulty"),
        estimate.get("risk"),
        estimate.get("needs_retrieval"),
        estimate.get("needs_tool"),
        _planned_nodes(row.get("plans") or []),
        executed,
        steps,
        row.get("stop_reason"),
        row.get("prediction"),
        row.get("gold_answer"),
        row.get("estimator_latency_s"),
        row.get("total_latency_s"),
        cheapest.get(row["item_id"]),
    )


def _routing_counts(rows: list[Row]) -> str:
    counts = Counter()
    for row in rows:
        estimate = row.get("estimate") or {}
        plans = row.get("plans") or []
        tier = None
        if plans:
            tier = next(
                (
                    node["params"].get("tier")
                    for node in plans[0]["nodes"]
                    if node["type"] == "llm"
                ),
                None,
            )
        counts[row["difficulty_label"], estimate.get("needs_retrieval"), tier] += 1
    return _table(
        (
            "Difficulty",
            "Estimator needs retrieval",
            "Initial answer model tier",
            "Items",
        ),
        (
            (*group, count)
            for group, count in sorted(
                counts.items(), key=lambda pair: tuple(map(str, pair[0]))
            )
        ),
    )


def _budget_rows(rows: list[Row]) -> str:
    details = []
    for row in rows:
        configured = (row.get("configured_budget") or {}).get("max_latency_s")
        plans = row.get("plans") or []
        budget = plans[0]["budget"] if plans else {}
        effective = budget.get("max_latency_s")
        used = row.get("estimator_latency_s")
        adjusted = row.get("estimator_latency_excl_backoff_s")
        charged = (
            adjusted
            if budget.get("budget_excludes_backoff") and adjusted is not None
            else used
        )
        share = (
            f"{charged / effective:.1%}" if charged is not None and effective else None
        )
        details.append(
            (
                row["item_id"],
                row["difficulty_label"],
                used,
                configured,
                effective,
                share,
            )
        )
    return _table(
        (
            "Item ID",
            "Difficulty",
            "Estimator latency before execution (s)",
            "Configured risk budget (s)",
            "Effective plan budget (s)",
            "Share used by estimator",
        ),
        details,
    )


def diagnose_routes(source: Path = RAW_LOG, output: Path = REPORT) -> None:
    rows = list(read_rows(source))
    cheapest = _cheapest_correct(rows)
    routed = [row for row in rows if row["system"] == "neuroroute"]
    sections = [
        f"# NeuroRoute route diagnostics\n\nSource `{source.as_posix()}`. A dash marks an unavailable field or baseline choice.",
        "## Incorrect items\n\n"
        + _table(
            _ITEM_COLUMNS,
            (_item_details(row, cheapest) for row in routed if not row["correct"]),
        ),
        "## Easy items\n\n"
        + _table(
            _ITEM_COLUMNS,
            (
                _item_details(row, cheapest)
                for row in routed
                if row["difficulty_label"] == "easy"
            ),
        ),
        "## Estimator retrieval flags and initial model tier\n\n"
        + _routing_counts(routed),
        "## Latency budget before execution\n\nThe effective budget is the recorded first plan's latency cap.\n\n"
        + _budget_rows(routed),
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n\n".join(sections) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    diagnose_routes()
    print(f"Wrote {REPORT}")
