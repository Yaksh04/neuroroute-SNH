from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from time import perf_counter

from .confidence import (
    ConfidenceSettings,
    collect_signals,
    combine_confidence,
    normalize_answer,
)
from .config import ConfigError, load_config
from .estimator import Estimator, EstimatorOutput
from .estimator.prompted import PromptedEstimator
from .executor import PassageRetriever, build_execution_nodes, execute_plan
from .llm import LLMClient
from .nodes.base import Node
from .planner import PlannerSettings, generate_plan, load_settings
from .types import ExecutionPlan, PlanNode, RunAttempt, RunTrace

_NEXT_TIER = {"small": "medium", "medium": "large"}
_BUDGET_STOPS = ("max_cost", "max_latency_s")


@dataclass
class _LocalRetriever:
    index: PassageRetriever | None = None

    def retrieve(self, query: str, k: int = 5) -> list[tuple[str, float, str]]:
        if self.index is None:
            from .retriever import Retriever

            self.index = Retriever.load()
        return self.index.retrieve(query, k=k)


@dataclass(frozen=True)
class Orchestrator:
    client: LLMClient
    settings: PlannerSettings
    estimator: Estimator | None = None
    retriever: PassageRetriever = field(default_factory=_LocalRetriever)

    @classmethod
    def from_config(cls) -> "Orchestrator":
        return cls(LLMClient(load_config()), load_settings())

    def execution_nodes(
        self, *, sampling_temperature: float | None = None
    ) -> dict[str, Node]:
        return build_execution_nodes(
            self.client, self.retriever, sampling_temperature=sampling_temperature
        )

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
            self.estimator
            if self.estimator is not None
            else PromptedEstimator(self.client)
        )
        started = perf_counter()
        estimate = estimator.estimate(query, attachment_types)
        estimator_latency = perf_counter() - started
        plan = generate_plan(estimate, self.settings)
        nodes = self.execution_nodes(sampling_temperature=confidence.temperature)
        threshold = confidence.thresholds[estimate.risk]
        attempts: list[RunAttempt] = []
        candidates: dict[str, int] = {}
        trace = None
        escalation = None
        prior_answer = ""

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
            )
            attempt = score_attempt(trace, confidence, escalation)
            answer_key = normalize_answer(attempt.answer)
            if answer_key:
                candidates[answer_key] = len(attempts)
            attempts.append(attempt)

            reason = _stop_reason(trace, attempt, threshold, prior_answer)
            if reason is not None:
                break
            next_plan = _escalate(plan, estimate, self.settings)
            if next_plan is None:
                reason = "no_escalation_available"
                break
            plan, escalation = next_plan
            prior_answer = answer_key

        attempt.stop_reason = reason
        trace.stop_reason = reason
        trace.attempts = attempts
        trace.estimate = estimate
        trace.answer_attempt = max(
            candidates.values(),
            key=lambda index: attempts[index].confidence,
            default=None,
        )
        best = (
            attempts[trace.answer_attempt] if trace.answer_attempt is not None else None
        )
        trace.final_answer = best.answer if best is not None else ""
        trace.confidence = best.confidence if best is not None else 0.0
        trace.low_confidence = (
            reason in _BUDGET_STOPS
            or not trace.final_answer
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
    if attempt.answer and attempt.confidence >= threshold:
        return "confidence_threshold"
    if prior_answer and normalize_answer(attempt.answer) == prior_answer:
        return "unchanged_answer"
    if trace.escalations >= trace.plan.budget.max_escalations:
        return "max_escalations"
    return None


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


def _escalate(
    plan: ExecutionPlan, estimate: EstimatorOutput, settings: PlannerSettings
) -> tuple[ExecutionPlan, str] | None:
    kinds = {step.type for step in plan.nodes}
    tier = str(next(step.params["tier"] for step in plan.nodes if step.type == "llm"))
    retrieval = "retriever" in kinds
    verify = "verifier" in kinds
    if not retrieval:
        retrieval, action = True, "add_retrieval"
    elif tier in _NEXT_TIER:
        tier, action = _NEXT_TIER[tier], "upgrade_model"
    elif not verify:
        verify, action = True, "add_verifier"
    else:
        return None
    revised = replace(estimate, needs_retrieval=retrieval)
    return generate_plan(revised, settings, tier=tier, verify=verify), action
