import csv
import json
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Any

from bench._jsonl import read_rows

SYSTEM_NAMES = {
    "always_small": "Always small",
    "always_large": "Always large",
    "fixed_pipeline": "Fixed pipeline",
    "neuroroute": "NeuroRoute",
}
STATUS_NAMES = {
    "ok": "Completed",
    "parse_failed": "Parse failed",
    "api_error": "API error",
    "skipped": "Skipped",
    "recorded": "Recorded",
    "planned": "Planned",
}
_NODE_NAMES = {
    "llm": "Answer model",
    "sample": "Answer sample",
    "retriever": "Retrieval",
    "calculator": "Calculator",
    "verifier": "Verifier",
    "vision": "Image demo",
    "asr": "Audio demo",
}
_NODE_COLORS = {
    "ok": ("#143D38", "#75E5C5"),
    "parse_failed": ("#4A351F", "#FFCB8A"),
    "api_error": ("#4D2633", "#F8A0AD"),
    "skipped": ("#243247", "#AEC1D8"),
    "recorded": ("#203957", "#91BDFF"),
    "planned": ("#1B2739", "#889DB7"),
}
_DEMO_BASELINES = {
    "always-small": "always_small",
    "always-large": "always_large",
    "fixed-rag-medium": "fixed_pipeline",
}


@dataclass(frozen=True)
class NodeView:
    id: str
    name: str
    status: str
    depends_on: tuple[str, ...] = ()
    latency: float | None = None
    cost: float | None = None


@dataclass(frozen=True)
class AttemptView:
    nodes: tuple[NodeView, ...]
    confidence: float | None = None
    rung: str | None = None
    failure: str | None = None
    has_plan: bool = True


@dataclass(frozen=True)
class TraceView:
    answer: str
    confidence: float | None
    stop_reason: str | None
    latency: float | None
    cost: float | None
    estimator_latency: float | None
    estimator_cost: float | None
    attempts: tuple[AttemptView, ...]


@dataclass
class ReplayCase:
    query: str
    source: str
    runs: dict[str, TraceView] = field(default_factory=dict)


def number(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return numeric if isfinite(numeric) else None


def money(value: float | None) -> str:
    return f"${value:,.6f}" if value is not None else "—"


def seconds(value: float | None) -> str:
    return f"{value:.3f} s" if value is not None else "—"


def percent(value: float | None) -> str:
    return f"{value:.1%}" if value is not None else "—"


def _index_metrics(rows: list[dict[str, Any]]) -> dict[tuple[int, str], dict[str, Any]]:
    return {(row.get("attempt", 0), row["node"]): row for row in rows}


def _node_view(
    step: dict[str, Any],
    result: dict[str, Any] | None,
    metrics: dict[str, Any] | None,
) -> NodeView:
    node_id = step["id"]
    kind = step.get("type", node_id)
    name = _NODE_NAMES.get(kind, kind.replace("_", " ").capitalize())
    tier = step.get("params", {}).get("tier")
    if tier:
        name += f" · {tier}"
    status = "recorded" if metrics is not None else "planned"
    if result is not None:
        status = (
            "skipped"
            if result.get("extra", {}).get("skipped")
            else result.get("status", "recorded")
        )
    if metrics is not None:
        cost, latency = (
            number(metrics.get("cost_usd")),
            number(metrics.get("latency_s")),
        )
    else:
        records = result.get("records", []) if result is not None else []
        fresh = [call for call in records if not call.get("cached")]
        cost = sum(call["cost_usd"] for call in fresh) if records else None
        latency = sum(call["latency_s"] for call in fresh) if fresh else None
    return NodeView(
        node_id, name, status, tuple(step.get("depends_on", ())), latency, cost
    )


def from_trace(trace: dict[str, Any]) -> TraceView:
    totals = trace["totals"]
    metrics = _index_metrics(trace.get("node_metrics", []))
    attempts = []
    for index, attempt in enumerate(trace.get("attempts") or [trace]):
        results = attempt.get("node_results", {})
        nodes = tuple(
            _node_view(step, results.get(step["id"]), metrics.get((index, step["id"])))
            for step in attempt["plan"]["nodes"]
        )
        attempts.append(
            AttemptView(
                nodes,
                number(attempt.get("confidence")),
                attempt.get("escalation"),
                attempt.get("failure_reason"),
            )
        )
    return TraceView(
        trace["final_answer"],
        number(trace.get("confidence")),
        trace.get("stop_reason"),
        number(totals.get("latency_s")),
        number(totals.get("cost_usd")),
        number(totals.get("estimator_latency_s")),
        number(totals.get("estimator_cost_usd")),
        tuple(attempts),
    )


def from_benchmark(row: dict[str, Any]) -> TraceView:
    plans = row.get("plans", [])
    escalations = row.get("escalations", [])
    metrics = _index_metrics(row.get("nodes", []))
    attempt_count = max(
        len(plans),
        len(escalations) + 1,
        max((index + 1 for index, _ in metrics), default=0),
    )
    attempts = []
    for index in range(attempt_count):
        has_plan = index < len(plans)
        steps = (
            plans[index]["nodes"]
            if has_plan
            else [{"id": node_id} for i, node_id in metrics if i == index]
        )
        nodes = tuple(
            _node_view(step, None, metrics.get((index, step["id"]))) for step in steps
        )
        escalation = escalations[index - 1] if 0 < index <= len(escalations) else {}
        attempts.append(
            AttemptView(
                nodes,
                rung=escalation.get("rung"),
                failure=escalation.get("failure_reason"),
                has_plan=has_plan,
            )
        )
    return TraceView(
        row["prediction"],
        number(row.get("confidence")),
        row.get("stop_reason"),
        number(row.get("total_latency_s")),
        number(row.get("total_cost_usd")),
        number(row.get("estimator_latency_s")),
        number(row.get("estimator_cost_usd")),
        tuple(attempts),
    )


def _rows(path: Path) -> list[dict[str, Any]]:
    return list(read_rows(path)) if path.is_file() else []


def load_replays(results: Path, dataset: Path) -> list[ReplayCase]:
    demos: dict[str, ReplayCase] = {}
    demo_file = results / "demo-query-live.jsonl"
    for row in _rows(demo_file):
        system = (
            "neuroroute"
            if row.get("kind") == "adaptive"
            else _DEMO_BASELINES.get(row.get("case"))
        )
        if system is not None:
            trace = row["trace"]
            query = trace["query"]
            demos.setdefault(query, ReplayCase(query, demo_file.name)).runs[system] = (
                from_trace(trace)
            )
    for path in sorted(results.glob("demo-*-trace.json")):
        trace = json.loads(path.read_text(encoding="utf-8-sig"))
        query = trace["query"]
        if query not in demos:
            demos[query] = ReplayCase(
                query, path.name, {"neuroroute": from_trace(trace)}
            )

    questions = {
        row["id"]: row["question"] for row in _rows(dataset) if row["split"] == "test"
    }
    archive: dict[tuple[str, str], ReplayCase] = {}
    for path in sorted((results / "raw").glob("*.jsonl"), reverse=True):
        if path.name.endswith(".rescored.jsonl"):
            continue
        for row in _rows(path):
            item_id, system = row.get("item_id"), row.get("system")
            if (
                row.get("split") != "test"
                or item_id not in questions
                or system not in SYSTEM_NAMES
            ):
                continue
            source = f"raw/{path.name}"
            query = questions[item_id]
            case = archive.setdefault((source, item_id), ReplayCase(query, source))
            case.runs[system] = from_benchmark(row)
    return sorted(demos.values(), key=lambda case: -len(case.runs)) + list(
        archive.values()
    )


def graph_dot(attempt: AttemptView) -> str:
    lines = [
        'digraph { graph [rankdir=LR bgcolor="transparent" nodesep=0.25 ranksep=0.6 pad=0.12]',
        'node [shape=box style="rounded,filled" fontname="Arial" fontsize=11 margin="0.16,0.09" fontcolor="#EEF6FF"]',
        'edge [color="#748CA9" arrowsize=0.75 penwidth=1.4]',
    ]
    ids = {node.id: f"n{index}" for index, node in enumerate(attempt.nodes)}
    for node in attempt.nodes:
        fill, border = _NODE_COLORS.get(node.status, _NODE_COLORS["recorded"])
        label = json.dumps(
            f"{node.name}\n{STATUS_NAMES.get(node.status, node.status)}",
            ensure_ascii=False,
        )
        lines.append(
            f'{ids[node.id]} [label={label} fillcolor="{fill}" color="{border}"]'
        )
        lines.extend(
            f"{ids[dep]} -> {ids[node.id]}" for dep in node.depends_on if dep in ids
        )
    return "\n".join([*lines, "}"])


def read_summary(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def project_costs(
    adaptive: float, baseline: float
) -> list[tuple[int, float, float, float]]:
    return [
        (count, baseline * count, adaptive * count, (baseline - adaptive) * count)
        for count in (10_000, 1_000_000)
    ]
