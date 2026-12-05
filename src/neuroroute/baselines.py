from collections.abc import Sequence

from .estimator import EstimatorOutput
from .executor import execute_plan
from .orchestrator import Orchestrator, score_attempt
from .planner import generate_plan
from .types import RunTrace


def run_always_small(
    query: str,
    attachments: Sequence[str] | None = None,
    *,
    runtime: Orchestrator | None = None,
) -> RunTrace:
    return _run_baseline(query, attachments, "small", False, runtime)


def run_always_large(
    query: str,
    attachments: Sequence[str] | None = None,
    *,
    runtime: Orchestrator | None = None,
) -> RunTrace:
    return _run_baseline(query, attachments, "large", False, runtime)


def run_fixed_pipeline(
    query: str,
    attachments: Sequence[str] | None = None,
    *,
    runtime: Orchestrator | None = None,
) -> RunTrace:
    return _run_baseline(query, attachments, "medium", True, runtime)


def _run_baseline(
    query: str,
    attachments: Sequence[str] | None,
    tier: str,
    retrieval: bool,
    runtime: Orchestrator | None,
) -> RunTrace:
    active = runtime if runtime is not None else Orchestrator.from_config()
    fixed = EstimatorOutput(0.0, "low", retrieval, False, "text", "Fixed policy")
    plan = generate_plan(fixed, active.settings, tier=tier, verify=False)
    trace = execute_plan(
        plan,
        query,
        active.execution_nodes(),
        inputs={"attachments": tuple(attachments or ())},
    )
    budget_stopped = trace.stop_reason is not None
    trace.stop_reason = trace.stop_reason or "completed"
    attempt = score_attempt(trace, active.settings.confidence)
    trace.attempts = [attempt]
    trace.answer_attempt = 0 if trace.final_answer else None
    trace.confidence = attempt.confidence
    confidence = active.settings.confidence
    threshold = confidence.thresholds[fixed.risk] if confidence is not None else 0.0
    trace.low_confidence = (
        budget_stopped or not trace.final_answer or trace.confidence < threshold
    )
    return trace
