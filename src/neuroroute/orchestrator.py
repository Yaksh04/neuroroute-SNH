from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
from math import ceil
from time import perf_counter
from typing import TYPE_CHECKING

from .confidence import (
    ConfidenceSettings,
    collect_signals,
    combine_confidence,
    normalize_answer,
    retrieval_score,
)
from .config import ConfigError, load_config
from .estimator import Estimator, EstimatorOutput
from .estimator.heuristic import HeuristicEstimator
from .estimator.prompted import PromptedEstimator
from .executor import PassageRetriever, build_execution_nodes, execute_plan
from .llm import LLMClient
from .nodes.base import Node
from .planner import PlannerSettings, generate_plan, load_settings
from .types import (
    ExecutionPlan,
    FailureReason,
    NodeResult,
    PlanNode,
    RunAttempt,
    RunTrace,
)

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from .retriever import Retriever

_NEXT_TIER = {"small": "medium", "medium": "large"}
_BUDGET_STOPS = ("max_cost", "max_latency_s")
_TOKEN_FAILURES = ("length_truncated", "parse_failed")


@dataclass
class _LocalRetriever:
    index: Retriever | None = None

    def _loaded_index(self) -> Retriever:
        if self.index is None:
            from .retriever import Retriever

            self.index = Retriever.load()
        return self.index

    def retrieve(self, query: str, k: int = 5) -> list[tuple[str, float, str]]:
        return self._loaded_index().retrieve(query, k=k)

    def embed_queries(self, queries: Sequence[str]) -> NDArray[np.float32]:
        return self._loaded_index().embed_queries(queries)


@dataclass(frozen=True)
class _ProbedRetrieval:
    node: Node
    question: str
    k: int
    result: NodeResult

    def run(self, inputs: dict[str, object], context: dict[str, object]) -> NodeResult:
        if inputs.get("question") == self.question and inputs.get("k") == self.k:
            return self.result
        return self.node.run(inputs, context)


@dataclass(frozen=True)
class Orchestrator:
    client: LLMClient
    settings: PlannerSettings
    estimator: Estimator | None = None
    retriever: PassageRetriever = field(default_factory=_LocalRetriever)

    @classmethod
    def from_config(cls) -> Orchestrator:
        return cls(LLMClient(load_config()), load_settings())

    def execution_nodes(
        self, *, sampling_temperature: float | None = None
    ) -> dict[str, Node]:
        return build_execution_nodes(
            self.client, self.retriever, sampling_temperature=sampling_temperature
        )

    @cached_property
    def _configured_estimator(self) -> Estimator:
        if self.settings.estimator == "heuristic":
            return HeuristicEstimator()
        prompted = PromptedEstimator(self.client)
        if self.settings.estimator == "fast":
            from .estimator.fast import FastEstimator, QueryEmbedder

            if not isinstance(self.retriever, QueryEmbedder):
                raise ConfigError(
                    "The fast estimator requires a retriever with query embeddings"
                )
            return FastEstimator.load(self.retriever, prompted, self.settings)
        return prompted

    def run_query(
        self, query: str, attachments: Sequence[str] | None = None
    ) -> RunTrace:
        """Run one query, carrying its original budget across all escalation attempts."""
        confidence = self.settings.confidence
        if confidence is None:
            raise ConfigError(
                "Set confidence weights and thresholds in config/settings.yaml"
            )

        attachment_types = tuple(attachments or ())
        estimator = (
            self.estimator if self.estimator is not None else self._configured_estimator
        )
        started = perf_counter()
        estimate = estimator.estimate(query, attachment_types)
        estimator_latency = perf_counter() - started
        plan = generate_plan(estimate, self.settings)
        nodes = self.execution_nodes(sampling_temperature=confidence.temperature)
        threshold = confidence.thresholds[estimate.risk]
        review_retrieval = (
            self.settings.conditional_retrieval_review
            and estimate.route in ("rag_medium", "needs_retrieval")
            and estimate.risk == "medium"
            and estimate.needs_retrieval
            and not estimate.fallback_used
            and estimate.modality == "text"
            and not estimate.needs_tool
            and estimate.route_confidence is not None
            and estimate.route_confidence >= self.settings.fallback_threshold
        )
        sample_skip_reason = (
            partial(_sample_skip_reason, confidence, threshold)
            if review_retrieval
            or (confidence.gate_low_risk_samples and estimate.risk == "low")
            else None
        )
        attempts: list[RunAttempt] = []
        candidates: dict[str, int] = {}
        trace = None
        escalation = None
        prior_answer = ""
        probe = None

        while True:
            trace = execute_plan(
                _with_samples(plan, confidence.samples),
                query,
                nodes,
                inputs={"attachments": attachment_types},
                estimator_output=estimate if trace is None else None,
                estimator_latency_s=estimator_latency,
                escalations=len(attempts),
                previous_trace=trace,
                sample_skip_reason=sample_skip_reason,
            )
            attempt = score_attempt(trace, confidence, escalation)
            attempt.failure_reason, failed_node = _classify_failure(attempt, threshold)
            if (
                estimate.merged_routes
                and estimate.risk == "high"
                and "verifier" not in {step.type for step in plan.nodes}
                and attempt.answer
                and attempt.failure_reason in (None, "low_confidence")
            ):
                attempt.failure_reason = "verification_required"
            answer_key = normalize_answer(attempt.answer)
            if answer_key:
                previous = candidates.get(answer_key)
                if previous is None or _answer_rank(attempt) >= _answer_rank(
                    attempts[previous]
                ):
                    candidates[answer_key] = len(attempts)
            attempts.append(attempt)

            reason = _stop_reason(trace, attempt, threshold, prior_answer)
            if reason is not None:
                break
            add_retrieval = False
            if attempt.failure_reason == "low_confidence" and "retriever" not in {
                step.type for step in plan.nodes
            }:
                if not estimate.needs_retrieval and probe is None:
                    probe = _probe_retrieval(trace, nodes, self.settings.retrieval_k)
                if probe is not None:
                    attempt.retrieval_probe_score = retrieval_score(probe.result)
                if trace.stop_reason is not None:
                    reason = trace.stop_reason
                    break
                score = attempt.retrieval_probe_score
                add_retrieval = estimate.needs_retrieval or (
                    score is not None and score > self.settings.retrieval_min_score
                )
            next_plan = _escalate(
                plan,
                estimate,
                self.settings,
                self.client,
                attempt.failure_reason,
                failed_node=failed_node,
                add_retrieval=add_retrieval,
                review_retrieval=review_retrieval,
            )
            if next_plan is None:
                reason = "no_escalation_available"
                break
            plan, escalation = next_plan
            attempt.next_rung = escalation
            if add_retrieval and probe is not None:
                nodes["retriever"] = probe
            prior_answer = answer_key

        attempt.stop_reason = reason
        trace.stop_reason = reason
        trace.attempts = attempts
        trace.estimate = estimate
        trace.answer_attempt = max(
            candidates.values(),
            key=lambda index: _answer_rank(attempts[index]),
            default=None,
        )
        best = (
            attempts[trace.answer_attempt] if trace.answer_attempt is not None else None
        )
        trace.final_answer = best.answer if best is not None else ""
        trace.confidence = best.confidence if best is not None else 0.0
        trace.low_confidence = (
            reason in _BUDGET_STOPS
            or best is None
            or best.failure_reason is not None
            or trace.confidence < threshold
        )
        return trace


def run_query(query: str, attachments: Sequence[str] | None = None) -> RunTrace:
    return Orchestrator.from_config().run_query(query, attachments)


def score_attempt(
    trace: RunTrace, settings: ConfidenceSettings | None, escalation: str | None = None
) -> RunAttempt:
    signals = collect_signals(trace)
    if settings is None:
        confidence = trace.confidence or 0.0
    else:
        confidence = combine_confidence(signals, settings.weights)
    return RunAttempt(
        plan=trace.plan,
        node_results=trace.node_results,
        answer=trace.final_answer,
        confidence=confidence,
        signals=signals.features(),
        escalation=escalation,
        stop_reason=trace.stop_reason,
    )


def _stop_reason(
    trace: RunTrace, attempt: RunAttempt, threshold: float, prior_answer: str
) -> str | None:
    if trace.stop_reason is not None:
        return trace.stop_reason
    if (
        attempt.answer
        and attempt.failure_reason is None
        and attempt.confidence >= threshold
    ):
        return "confidence_threshold"
    if (
        attempt.failure_reason == "low_confidence"
        and prior_answer
        and normalize_answer(attempt.answer) == prior_answer
    ):
        return "unchanged_answer"
    if trace.escalations >= trace.plan.budget.max_escalations:
        return "max_escalations"
    return None


def _classify_failure(
    attempt: RunAttempt, threshold: float
) -> tuple[FailureReason | None, str | None]:
    for node_id in ("llm", "verifier"):
        result = attempt.node_results.get(node_id)
        if result is None or result.extra.get("skipped"):
            continue
        if result.status == "api_error":
            return "api_error", node_id
        if result.records and result.records[-1].finish_reason == "length":
            return "length_truncated", node_id
        if result.status == "parse_failed":
            if any(record.finish_reason == "length" for record in result.records):
                return "length_truncated", node_id
            return "parse_failed", node_id
        if (
            node_id == "verifier"
            and result.extra.get("verdict", result.output) == "contradicts"
        ):
            return "verifier_contradicts", node_id
    if "llm" in attempt.node_results and (
        not attempt.answer or attempt.confidence < threshold
    ):
        return "low_confidence", None
    return None, None


def _answer_rank(attempt: RunAttempt) -> tuple[bool, float]:
    return attempt.failure_reason in (None, "low_confidence"), attempt.confidence


def _probe_retrieval(
    trace: RunTrace, nodes: dict[str, Node], k: int
) -> _ProbedRetrieval:
    query = trace.query
    asr = trace.node_results.get("asr")
    if asr is not None and asr.status == "ok" and asr.output.strip():
        query = asr.output
    probe_plan = ExecutionPlan(
        [PlanNode("retriever", "retriever", {"k": k})], trace.plan.budget
    )
    probe = execute_plan(
        probe_plan, query, nodes, escalations=trace.escalations, previous_trace=trace
    )
    trace.totals, trace.stop_reason = probe.totals, probe.stop_reason
    trace.node_metrics = probe.node_metrics
    return _ProbedRetrieval(
        nodes["retriever"], query, k, probe.node_results["retriever"]
    )


def _with_samples(plan: ExecutionPlan, count: int) -> ExecutionPlan:
    answer = next(step for step in plan.nodes if step.type == "llm")
    if answer.params["tier"] not in _NEXT_TIER or not count:
        return plan
    samples = [
        PlanNode(
            f"sample_{number}",
            "sample",
            dict(answer.params),
            [answer.id, *answer.depends_on],
        )
        for number in range(1, count + 1)
    ]
    return replace(plan, nodes=[*plan.nodes, *samples])


def _sample_skip_reason(
    settings: ConfidenceSettings, threshold: float, trace: RunTrace
) -> str | None:
    answer = trace.node_results["llm"]
    if answer.status != "ok" or not answer.output.strip():
        return "No candidate answer"
    if answer.records and answer.records[-1].finish_reason == "length":
        return "Candidate answer truncated"
    if combine_confidence(collect_signals(trace), settings.weights) >= threshold:
        return "Confidence threshold met"
    return None


def _escalate(
    plan: ExecutionPlan,
    estimate: EstimatorOutput,
    settings: PlannerSettings,
    client: LLMClient,
    failure: FailureReason | None,
    *,
    failed_node: str | None,
    add_retrieval: bool,
    review_retrieval: bool = False,
) -> tuple[ExecutionPlan, str] | None:
    if failure is None:
        return None
    steps = {step.id: step for step in plan.nodes}
    if failure in _TOKEN_FAILURES and failed_node is not None:
        step = steps[failed_node]
        if "max_tokens" not in step.params:
            model = client.get_model(str(step.params["tier"]))
            cap = ceil(model.max_tokens * settings.retry_max_tokens_multiplier)
            raised = replace(step, params={**step.params, "max_tokens": cap})
            return replace(
                plan,
                nodes=[raised if node.id == step.id else node for node in plan.nodes],
            ), "increase_max_tokens"

    tier = str(steps["llm"].params["tier"])
    next_tier = _NEXT_TIER.get(tier)
    verify = "verifier" in steps
    if failure == "verification_required" or (
        (estimate.merged_routes or review_retrieval)
        and failure == "low_confidence"
        and not verify
        and not add_retrieval
    ):
        verify, action = True, "add_verifier"
    elif add_retrieval:
        action = "add_retrieval"
    elif next_tier is not None and (
        settings.allow_large_answer_tier or next_tier != "large"
    ):
        tier, action = next_tier, "upgrade_model"
    else:
        return None
    revised = replace(estimate, needs_retrieval=add_retrieval or "retriever" in steps)
    next_plan = generate_plan(revised, settings, tier=tier, verify=verify)
    # Keep a raised cap on nodes that keep their tier. A new tier starts at its own cap.
    for node in next_plan.nodes:
        previous = steps.get(node.id)
        if (
            previous is not None
            and "max_tokens" in previous.params
            and previous.params.get("tier") == node.params.get("tier")
        ):
            node.params["max_tokens"] = previous.params["max_tokens"]
    return next_plan, action
