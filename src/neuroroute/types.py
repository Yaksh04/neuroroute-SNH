from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from .estimator import EstimatorOutput

CallStatus = Literal["ok", "parse_failed", "api_error"]
FailureReason = Literal[
    "length_truncated",
    "parse_failed",
    "low_confidence",
    "verifier_contradicts",
    "verification_required",
    "api_error",
]


@dataclass
class CallRecord:
    node: str
    model: str
    tokens_in: int | None
    tokens_out: int | None
    latency_s: float
    cost_usd: float
    cached: bool = False
    status: CallStatus = "ok"
    finish_reason: str | None = None
    raw_failure_text: str | None = None
    status_code: int | None = None
    error_code: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    retry_count: int | None = None
    backoff_seconds: float | None = None
    request_seconds: float | None = None


@dataclass
class NodeResult:
    output: str
    records: list[CallRecord] = field(default_factory=list)
    extra: dict[str, object] = field(default_factory=dict)
    status: CallStatus = "ok"


@dataclass
class PlanNode:
    id: str
    type: str
    params: dict[str, object] = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)


@dataclass
class BudgetSpec:
    max_cost: float
    max_latency_s: float
    max_escalations: int
    budget_excludes_backoff: bool = True


@dataclass
class ExecutionPlan:
    nodes: list[PlanNode]
    budget: BudgetSpec


@dataclass
class RunTotals:
    tokens_in: int = 0
    tokens_out: int = 0
    latency_s: float = 0.0
    cost_usd: float = 0.0
    estimator_cost_usd: float = 0.0
    estimator_latency_s: float = 0.0
    latency_excl_backoff_s: float | None = 0.0
    estimator_latency_excl_backoff_s: float | None = 0.0


@dataclass
class NodeMetrics:
    node: str
    attempt: int
    cost_usd: float
    latency_s: float
    cached: bool
    latency_excl_backoff_s: float | None = None


@dataclass
class RunAttempt:
    plan: ExecutionPlan
    node_results: dict[str, NodeResult]
    answer: str
    confidence: float
    signals: dict[str, float | None]
    escalation: str | None = None
    stop_reason: str | None = None
    failure_reason: FailureReason | None = None
    next_rung: str | None = None
    retrieval_probe_score: float | None = None


@dataclass
class RunTrace:
    query: str
    plan: ExecutionPlan
    node_results: dict[str, NodeResult] = field(default_factory=dict)
    confidence: float | None = None
    escalations: int = 0
    final_answer: str = ""
    totals: RunTotals = field(default_factory=RunTotals)
    records: list[CallRecord] = field(default_factory=list)
    stop_reason: str | None = None
    estimate: EstimatorOutput | None = None
    attempts: list[RunAttempt] = field(default_factory=list)
    answer_attempt: int | None = None
    low_confidence: bool = False
    node_metrics: list[NodeMetrics] = field(default_factory=list)
