import csv
import json
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Any

import yaml

from bench._jsonl import read_rows

FROZEN_REPORT = "document-routing-2026-12-08"
RESCORED_RUN = "live-test-2026-12-06.rescored"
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
    cached: bool | None = None
    output: str = ""
    evidence: tuple[tuple[str, float, str], ...] = ()


@dataclass(frozen=True)
class AttemptView:
    nodes: tuple[NodeView, ...]
    confidence: float | None = None
    rung: str | None = None
    failure: str | None = None
    has_plan: bool = True
    signals: dict[str, float | None] = field(default_factory=dict)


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
    estimate: dict[str, Any] = field(default_factory=dict)
    budget: dict[str, Any] = field(default_factory=dict)
    calls: tuple[dict[str, Any], ...] = ()
    tokens: float | None = None
    status: str | None = None
    escalation_count: int | None = None
    answer_attempt: int | None = None
    low_confidence: bool | None = None
    estimator: str | None = None
    correct: bool | None = None
    gold_answer: str | None = None


@dataclass
class ReplayCase:
    query: str
    source: str
    runs: dict[str, TraceView] = field(default_factory=dict)
    scenario: str | None = None


@dataclass(frozen=True)
class Evaluation:
    version: str
    run_id: str
    directory: Path
    accuracy_field: str
    rows: list[dict[str, str]]


@dataclass(frozen=True)
class EvaluationContext:
    v1: Evaluation
    v2: Evaluation
    evaluated_estimator: str
    frozen_policy: str
    live_estimator: str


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


def units(value: float | None) -> str:
    return f"{value:,.0f}" if value is not None else "—"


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
    if kind == "sample" and node_id.startswith("sample_"):
        name += f" {node_id.removeprefix('sample_')}"
    tier = step.get("params", {}).get("tier")
    if tier:
        name += f" · {tier}"
    status = "recorded" if metrics is not None else "planned"
    extra = result.get("extra", {}) if result is not None else {}
    records = result.get("records", []) if result is not None else []
    if result is not None:
        status = "skipped" if extra.get("skipped") else result.get("status", "recorded")
    if metrics is not None:
        cost, latency = (
            number(metrics.get("cost_usd")),
            number(metrics.get("latency_s")),
        )
    else:
        fresh = [call for call in records if not call.get("cached")]
        cost = sum(call["cost_usd"] for call in fresh) if records else None
        latency = sum(call["latency_s"] for call in fresh) if fresh else None
    cached = metrics.get("cached") if metrics is not None else None
    if cached is None and records:
        cached = any(call.get("cached") for call in records)
    return NodeView(
        node_id,
        name,
        status,
        tuple(step.get("depends_on", ())),
        latency,
        cost,
        cached,
        result.get("output", "") if result is not None else "",
        tuple(
            (passage, score, source)
            for passage, score, source in extra.get("matches", ())
        ),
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
                signals=attempt.get("signals", {}),
            )
        )
    tokens_in = number(totals.get("tokens_in"))
    tokens_out = number(totals.get("tokens_out"))
    answer = trace.get("node_results", {}).get("llm", {})
    return TraceView(
        trace["final_answer"],
        number(trace.get("confidence")),
        trace.get("stop_reason"),
        number(totals.get("latency_s")),
        number(totals.get("cost_usd")),
        number(totals.get("estimator_latency_s")),
        number(totals.get("estimator_cost_usd")),
        tuple(attempts),
        estimate=trace.get("estimate") or {},
        budget=trace["plan"].get("budget") or {},
        calls=tuple(trace.get("records", ())),
        tokens=tokens_in + tokens_out
        if tokens_in is not None and tokens_out is not None
        else None,
        status=answer.get("status") if not trace["final_answer"] else "ok",
        escalation_count=trace.get("escalations"),
        answer_attempt=trace.get("answer_attempt"),
        low_confidence=trace.get("low_confidence"),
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
        estimate=row.get("estimate") or {},
        budget=plans[0].get("budget", {}) if plans else {},
        calls=tuple(row.get("calls") or ()),
        tokens=number(row.get("total_tokens")),
        status=row.get("run_status"),
        escalation_count=len(escalations) if "escalations" in row else None,
        estimator=row.get("estimator_used") or row.get("estimator"),
        correct=row.get("correct"),
        gold_answer=row.get("gold_answer"),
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
            case = demos.setdefault(query, ReplayCase(query, demo_file.name))
            case.runs[system] = from_trace(trace)
            if system == "neuroroute":
                case.scenario = row.get("case")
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
        'digraph { graph [rankdir=LR bgcolor="transparent" nodesep=0.23 ranksep=0.46 pad=0.14]',
        'node [shape=box style="rounded,filled" fontname="Arial" fontsize=12 margin="0.17,0.12" penwidth=1.35 fontcolor="#EEF6FF"]',
        'edge [color="#7586A9" arrowsize=0.7 penwidth=1.45]',
    ]
    ids = {node.id: f"n{index}" for index, node in enumerate(attempt.nodes)}
    for node in attempt.nodes:
        fill, border = _NODE_COLORS.get(node.status, _NODE_COLORS["recorded"])
        status = STATUS_NAMES.get(node.status, node.status)
        if node.cached:
            status += " · cache hit"
        metrics = [
            value for value in (seconds(node.latency), money(node.cost)) if value != "—"
        ]
        label_lines = [node.name, status]
        if metrics:
            label_lines.append(" · ".join(metrics))
        label = json.dumps("\n".join(label_lines), ensure_ascii=False)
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


def _read_settings(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8-sig"))


def load_evaluations(results: Path, live_settings: Path) -> EvaluationContext:
    frozen = results / FROZEN_REPORT
    manifest = json.loads((frozen / "reproducibility.json").read_text(encoding="utf-8"))
    selected = frozen / Path(manifest["evaluation"]["settings_path"]).name
    settings = _read_settings(selected)
    policy = next(
        (
            path.stem
            for path in sorted(frozen.glob("*.yaml"))
            if path != selected and _read_settings(path) == settings
        ),
        None,
    )
    if policy is None:
        raise ValueError("The selected settings do not match an archived policy")
    return EvaluationContext(
        Evaluation(
            "v1",
            RESCORED_RUN,
            results,
            "rescored_accuracy",
            read_summary(results / "summary.csv"),
        ),
        Evaluation(
            "v2",
            Path(manifest["evaluation"]["raw_log"]).stem,
            frozen,
            "accuracy",
            read_summary(frozen / "summary.csv"),
        ),
        settings["estimator"],
        policy,
        _read_settings(live_settings)["estimator"],
    )


def evaluation_table(
    context: EvaluationContext, difficulty: str
) -> list[dict[str, str]]:
    table: dict[str, dict[str, str]] = {}
    for evaluation in (context.v1, context.v2):
        version = evaluation.version
        for row in evaluation.rows:
            if row["difficulty_label"] != difficulty:
                continue
            system = row["system"]
            cells = table.setdefault(
                system, {"System": SYSTEM_NAMES.get(system, system)}
            )
            accuracy = number(row.get(evaluation.accuracy_field))
            count = int(row["count"])
            cells[f"{version} accuracy"] = (
                f"{percent(accuracy)} ({round(accuracy * count)}/{count})"
                if accuracy is not None and count > 0
                else "—"
            )
            cells[f"{version} mean cost"] = money(number(row.get("average_cost_usd")))
            cells[f"{version} mean latency"] = seconds(
                number(row.get("average_latency_s"))
            )
            cells[f"{version} p95 latency"] = seconds(number(row.get("p95_latency_s")))
    return list(table.values())


def project_costs(
    adaptive: float, baseline: float
) -> list[tuple[int, float, float, float]]:
    return [
        (count, baseline * count, adaptive * count, (baseline - adaptive) * count)
        for count in (10_000, 1_000_000)
    ]
