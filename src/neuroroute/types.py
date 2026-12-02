from dataclasses import dataclass, field


@dataclass
class CallRecord:
    node: str
    model: str
    tokens_in: int
    tokens_out: int
    latency_s: float
    cost_usd: float
    cached: bool = False


@dataclass
class NodeResult:
    output: str
    records: list[CallRecord] = field(default_factory=list)
    extra: dict[str, object] = field(default_factory=dict)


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
