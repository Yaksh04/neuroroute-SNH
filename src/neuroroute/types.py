from dataclasses import dataclass, field
from typing import Literal

CallStatus = Literal["ok", "parse_failed", "api_error"]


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


@dataclass
class RunTrace:
    query: str
    plan: ExecutionPlan
    node_results: dict[str, NodeResult] = field(default_factory=dict)
    confidence: float | None = None
    escalations: int = 0
    final_answer: str = ""
    totals: RunTotals = field(default_factory=RunTotals)
