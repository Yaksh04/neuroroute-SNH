from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from graphlib import TopologicalSorter
from time import perf_counter
from typing import TYPE_CHECKING, Protocol

from ._json import read_score
from .estimator import EstimatorOutput
from .nodes.base import Node
from .nodes.calculator_node import CalculatorNode
from .nodes.llm_node import LLMNode, build_llm_nodes
from .nodes.verifier_node import VerifierNode
from .types import (
    CallRecord,
    ExecutionPlan,
    NodeMetrics,
    NodeResult,
    PlanNode,
    RunTrace,
)

if TYPE_CHECKING:
    from .llm import LLMClient


class PassageRetriever(Protocol):
    def retrieve(self, query: str, k: int = 5) -> list[tuple[str, float, str]]: ...


def build_execution_nodes(
    client: LLMClient,
    retriever: PassageRetriever | None = None,
    *,
    sampling_temperature: float | None = None,
) -> dict[str, Node]:
    """Bind plan types and tier parameters to the existing components."""
    nodes: dict[str, Node] = {"calculator": CalculatorNode()}
    for tier, node in build_llm_nodes(client).items():
        nodes[f"llm:{tier}"] = node
        nodes[f"verifier:{tier}"] = VerifierNode(client, tier)
        if sampling_temperature is not None and tier in ("small", "medium"):
            nodes[f"sample:{tier}"] = replace(
                node, temperature=sampling_temperature, use_cache=False
            )
    if retriever is not None:
        nodes["retriever"] = _RetrieverNode(retriever)
    return nodes


def execute_plan(
    plan: ExecutionPlan,
    query: str,
    nodes: Mapping[str, Node],
    *,
    estimator_output: EstimatorOutput | None = None,
    inputs: Mapping[str, object] | None = None,
    context: Mapping[str, object] | None = None,
    escalations: int = 0,
    previous_trace: RunTrace | None = None,
    estimator_latency_s: float = 0.0,
    sample_skip_reason: Callable[[RunTrace], str | None] | None = None,
) -> RunTrace:
    """Execute in dependency order and stop scheduling work once a cap is reached.

    Supply a calculator expression through inputs['expression'] when the query
    is prose. Call records retain cached metrics, while totals count fresh usage
    and actual execution time. The escalation count is carried in by the caller.
    """
    steps, order = _execution_order(plan)
    trace = RunTrace(query, plan, escalations=escalations)
    if previous_trace is not None:
        trace.records = previous_trace.records.copy()
        trace.node_metrics = previous_trace.node_metrics.copy()
        trace.totals = replace(previous_trace.totals)
    if estimator_output is not None:
        cost_before = trace.totals.cost_usd
        trace.totals.estimator_latency_s = max(
            estimator_latency_s, _record_calls(trace, estimator_output.records)
        )
        trace.totals.estimator_cost_usd = trace.totals.cost_usd - cost_before
        trace.totals.estimator_latency_excl_backoff_s = _record_latency(
            trace, trace.totals.estimator_latency_s, estimator_output.records
        )
    root_inputs = {**(inputs or {}), "question": query}
    root_context = dict(context or {})

    trace.stop_reason = _budget_stop_reason(trace)
    for node_id in order:
        if trace.stop_reason is not None:
            break
        step = steps[node_id]
        if step.type == "sample" and sample_skip_reason is not None:
            skipped = sample_skip_reason(trace)
            if skipped is not None:
                trace.node_results[node_id] = NodeResult("", extra={"skipped": skipped})
                continue
        started = perf_counter()
        dependencies = {key: trace.node_results[key] for key in step.depends_on}
        node_inputs, node_context = _prepare_step(
            step, steps, dependencies, root_inputs, root_context
        )
        result = _run_step(step, nodes, node_inputs, node_context)
        elapsed = perf_counter() - started

        trace.node_results[node_id] = result
        call_latency = _record_calls(trace, result.records)
        latency = max(elapsed, call_latency)
        latency_excl_backoff = _record_latency(trace, latency, result.records)
        trace.node_metrics.append(
            NodeMetrics(
                node_id,
                escalations,
                sum(record.cost_usd for record in result.records if not record.cached),
                latency,
                any(record.cached for record in result.records),
                latency_excl_backoff,
            )
        )
        trace.stop_reason = _budget_stop_reason(trace)

    _select_answer(trace, steps)
    return trace


def _execution_order(
    plan: ExecutionPlan,
) -> tuple[dict[str, PlanNode], tuple[str, ...]]:
    steps = {step.id: step for step in plan.nodes}
    if len(steps) != len(plan.nodes):
        raise ValueError("Plan contains duplicate node IDs")
    for step in plan.nodes:
        for dependency in step.depends_on:
            if dependency not in steps:
                raise ValueError(
                    f"Node {step.id!r} depends on unknown node {dependency!r}"
                )
    graph = {step.id: step.depends_on for step in plan.nodes}
    return steps, tuple(TopologicalSorter(graph).static_order())


def _prepare_step(
    step: PlanNode,
    steps: Mapping[str, PlanNode],
    dependencies: dict[str, NodeResult],
    root_inputs: dict[str, object],
    root_context: dict[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    inputs = {**root_inputs, **step.params}
    passages = list(_passages(root_context.get("passages", ())))
    for dependency_id, result in dependencies.items():
        if result.status != "ok":
            continue
        kind = steps[dependency_id].type
        if kind == "retriever":
            retrieved = _passages(result.extra.get("passages", ()))
            passages.extend(retrieved or ([result.output] if result.output else []))
        elif kind == "asr" and result.output.strip():
            inputs["question"] = result.output
        elif kind in ("vision", "calculator") and result.output.strip():
            label = "Image description" if kind == "vision" else "Calculator result"
            passages.append(f"{label}: {result.output}")
    if step.type == "calculator":
        inputs.setdefault("expression", inputs["question"])
    if step.type in ("verifier", "sample"):
        target = _verifier_target(step, steps, dependencies)
        if target is not None:
            inputs["candidate_answer"] = dependencies[target].output
    return inputs, {**root_context, "passages": passages, "dependencies": dependencies}


def _passages(value: object) -> Sequence[str]:
    if not isinstance(value, (list, tuple)) or not all(
        isinstance(item, str) for item in value
    ):
        raise ValueError("Passages must be a list or tuple of strings")
    return value


def _run_step(
    step: PlanNode,
    nodes: Mapping[str, Node],
    inputs: dict[str, object],
    context: dict[str, object],
) -> NodeResult:
    if step.type in ("verifier", "sample") and not inputs.get("candidate_answer"):
        return NodeResult(
            "", status="parse_failed", extra={"skipped": "No candidate answer"}
        )

    tier = step.params.get("tier")
    key = f"{step.type}:{tier}" if isinstance(tier, str) else step.type
    runner = nodes.get(step.id) or nodes.get(key) or nodes.get(step.type)
    if runner is not None:
        max_tokens = step.params.get("max_tokens")
        if isinstance(runner, (LLMNode, VerifierNode)) and isinstance(max_tokens, int):
            runner = replace(runner, max_tokens=max_tokens)
        result = runner.run(inputs, context)
        if step.type == "sample":
            return replace(
                result,
                records=[replace(record, node=step.id) for record in result.records],
            )
        return result
    if step.type in ("asr", "vision") and step.params.get("placeholder") is True:
        return NodeResult("", extra={"placeholder": True})
    raise ValueError(f"No implementation registered for node {step.id!r} ({key})")


def _record_latency(
    trace: RunTrace, latency: float, records: Sequence[CallRecord]
) -> float | None:
    trace.totals.latency_s += latency
    backoffs = [record.backoff_seconds for record in records if not record.cached]
    if None in backoffs:
        trace.totals.latency_excl_backoff_s = None
        return None
    adjusted = max(0.0, latency - sum(value for value in backoffs if value is not None))
    if trace.totals.latency_excl_backoff_s is not None:
        trace.totals.latency_excl_backoff_s += adjusted
    return adjusted


def _record_calls(trace: RunTrace, records: Sequence[CallRecord]) -> float:
    trace.records.extend(records)
    latency = 0.0
    for record in records:
        if record.cached:
            continue
        trace.totals.tokens_in += record.tokens_in or 0
        trace.totals.tokens_out += record.tokens_out or 0
        trace.totals.cost_usd += record.cost_usd
        latency += record.latency_s
    return latency


def _budget_stop_reason(trace: RunTrace) -> str | None:
    budget = trace.plan.budget
    if trace.escalations > budget.max_escalations:
        return "max_escalations"
    if trace.totals.cost_usd >= budget.max_cost:
        return "max_cost"
    adjusted = trace.totals.latency_excl_backoff_s
    latency = (
        adjusted
        if budget.budget_excludes_backoff and adjusted is not None
        else trace.totals.latency_s
    )
    if latency >= budget.max_latency_s:
        return "max_latency_s"
    return None


def _verifier_target(
    step: PlanNode, steps: Mapping[str, PlanNode], results: Mapping[str, NodeResult]
) -> str | None:
    for node_id in reversed(step.depends_on):
        result = results[node_id]
        if (
            steps[node_id].type == "llm"
            and result.status == "ok"
            and result.output.strip()
        ):
            return node_id
    return None


def _select_answer(trace: RunTrace, steps: Mapping[str, PlanNode]) -> None:
    candidates = [
        (node_id, result)
        for node_id, result in trace.node_results.items()
        if steps[node_id].type in ("llm", "calculator")
        and result.status == "ok"
        and result.output.strip()
    ]
    if not candidates:
        return

    answer_id, answer = max(
        candidates,
        key=lambda candidate: (
            steps[candidate[0]].type == "llm",
            read_score(candidate[1].extra.get("confidence")) or 0.0,
        ),
    )
    trace.final_answer = answer.output
    trace.confidence = read_score(answer.extra.get("confidence"))
    for node_id, result in trace.node_results.items():
        step = steps[node_id]
        if (
            step.type != "verifier"
            or result.status != "ok"
            or answer_id != _verifier_target(step, steps, trace.node_results)
        ):
            continue
        verdict = result.extra.get("verdict", result.output)
        if verdict == "contradicts":
            trace.confidence = 0.0
            return
        confidence = read_score(result.extra.get("confidence"))
        if verdict == "supports" and confidence is not None:
            trace.confidence = (
                confidence
                if trace.confidence is None
                else min(trace.confidence, confidence)
            )


@dataclass(frozen=True)
class _RetrieverNode:
    retriever: PassageRetriever

    def run(self, inputs: dict[str, object], context: dict[str, object]) -> NodeResult:
        question = inputs.get("question")
        k = inputs.get("k", 5)
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Retriever requires a non-empty question")
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("Retriever k must be a positive integer")
        try:
            matches = self.retriever.retrieve(question, k=k)
        except OSError as error:
            return NodeResult("", status="api_error", extra={"error": str(error)})
        passages = [text for text, _, _ in matches]
        return NodeResult(
            "\n\n".join(passages), extra={"passages": passages, "matches": matches}
        )
