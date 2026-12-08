import json
from dataclasses import asdict, dataclass
from pathlib import Path
from sys import float_info
from typing import cast

import yaml

from ._json import read_score
from .confidence import SIGNALS, ConfidenceSettings
from .config import ConfigError, _require_fields
from .estimator import EstimatorOutput
from .estimator.base import ESTIMATOR_NAMES, RISKS, EstimatorName, Risk
from .types import BudgetSpec, ExecutionPlan, PlanNode

_SETTINGS_FIELDS = (
    "medium_min_difficulty",
    "large_min_difficulty",
    "verifier_min_difficulty",
    "verifier_tier",
    "retrieval_k",
    "difficulty_budget_scale",
    "risk_budgets",
)
_DEFAULT_RETRY_MULTIPLIER = 2.0
_DEFAULT_RETRIEVAL_MIN_SCORE = 0.45


@dataclass(frozen=True)
class PlannerSettings:
    medium_min_difficulty: float
    large_min_difficulty: float
    verifier_min_difficulty: float
    verifier_tier: str
    retrieval_k: int
    difficulty_budget_scale: float
    risk_budgets: dict[Risk, BudgetSpec]
    confidence: ConfidenceSettings | None = None
    retry_max_tokens_multiplier: float = _DEFAULT_RETRY_MULTIPLIER
    retrieval_min_score: float = _DEFAULT_RETRIEVAL_MIN_SCORE
    benchmark_seed: int | None = None
    budget_excludes_backoff: bool = True
    allow_large_answer_tier: bool = True
    estimator: EstimatorName = "prompted"
    fallback_threshold: float = 0.7
    conditional_retrieval_review: bool = False


def load_settings(path: str | Path = "config/settings.yaml") -> PlannerSettings:
    try:
        document = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ConfigError(f"Could not load planner settings at {path}") from error
    settings = _require_fields(
        document,
        _SETTINGS_FIELDS,
        "planner settings",
        (
            "confidence",
            "retry_max_tokens_multiplier",
            "retrieval_min_score",
            "benchmark_seed",
            "budget_excludes_backoff",
            "allow_large_answer_tier",
            "estimator",
            "fallback_threshold",
            "conditional_retrieval_review",
        ),
    )
    settings = {
        "retry_max_tokens_multiplier": _DEFAULT_RETRY_MULTIPLIER,
        "retrieval_min_score": _DEFAULT_RETRIEVAL_MIN_SCORE,
        "fallback_threshold": 0.7,
        **settings,
    }
    medium = _threshold(settings, "medium_min_difficulty")
    large = _threshold(settings, "large_min_difficulty")
    if medium >= large:
        raise ConfigError("medium_min_difficulty must be below large_min_difficulty")
    verifier_tier = settings["verifier_tier"]
    if not isinstance(verifier_tier, str) or verifier_tier not in (
        "small",
        "medium",
        "large",
    ):
        raise ConfigError("verifier_tier must be small, medium, or large")
    risk_budgets = _require_fields(settings["risk_budgets"], RISKS, "risk_budgets")
    retry_multiplier = _read_number(
        settings["retry_max_tokens_multiplier"], "retry_max_tokens_multiplier"
    )
    if retry_multiplier <= 1:
        raise ConfigError("retry_max_tokens_multiplier must be greater than 1")
    budget_excludes_backoff = settings.get("budget_excludes_backoff", True)
    if not isinstance(budget_excludes_backoff, bool):
        raise ConfigError("budget_excludes_backoff must be a boolean")
    allow_large_answer_tier = settings.get("allow_large_answer_tier", True)
    if not isinstance(allow_large_answer_tier, bool):
        raise ConfigError("allow_large_answer_tier must be a boolean")
    estimator = settings.get("estimator", "prompted")
    if estimator not in ESTIMATOR_NAMES:
        raise ConfigError("estimator must be fast, prompted, or heuristic")
    conditional_review = settings.get("conditional_retrieval_review", False)
    if not isinstance(conditional_review, bool):
        raise ConfigError("conditional_retrieval_review must be a boolean")
    return PlannerSettings(
        medium_min_difficulty=medium,
        large_min_difficulty=large,
        verifier_min_difficulty=_threshold(settings, "verifier_min_difficulty"),
        verifier_tier=verifier_tier,
        retrieval_k=_read_integer(settings["retrieval_k"], "retrieval_k", minimum=1),
        difficulty_budget_scale=_read_number(
            settings["difficulty_budget_scale"], "difficulty_budget_scale"
        ),
        risk_budgets={
            risk: _read_budget(risk_budgets[risk], risk, budget_excludes_backoff)
            for risk in RISKS
        },
        confidence=_read_confidence_settings(settings["confidence"])
        if "confidence" in settings
        else None,
        retry_max_tokens_multiplier=retry_multiplier,
        retrieval_min_score=_threshold(settings, "retrieval_min_score"),
        benchmark_seed=_read_integer(
            settings["benchmark_seed"], "benchmark_seed", minimum=0
        )
        if "benchmark_seed" in settings
        else None,
        budget_excludes_backoff=budget_excludes_backoff,
        allow_large_answer_tier=allow_large_answer_tier,
        estimator=cast(EstimatorName, estimator),
        fallback_threshold=_threshold(settings, "fallback_threshold"),
        conditional_retrieval_review=conditional_review,
    )


def generate_plan(
    estimator_output: EstimatorOutput,
    settings: PlannerSettings,
    *,
    tier: str | None = None,
    verify: bool | None = None,
) -> ExecutionPlan:
    difficulty = read_score(estimator_output.difficulty)
    if difficulty is None:
        raise ValueError("Estimator difficulty must be in [0, 1]")

    nodes: list[PlanNode] = []
    preprocessing: list[str] = []
    if estimator_output.modality in ("audio", "image"):
        kind = "asr" if estimator_output.modality == "audio" else "vision"
        nodes.append(PlanNode(kind, kind, {"placeholder": True}))
        preprocessing.append(kind)

    answer_dependencies = preprocessing.copy()
    if estimator_output.needs_retrieval:
        nodes.append(
            PlanNode(
                "retriever",
                "retriever",
                {"k": settings.retrieval_k},
                preprocessing.copy(),
            )
        )
        answer_dependencies.append("retriever")
    if estimator_output.needs_tool:
        nodes.append(
            PlanNode("calculator", "calculator", depends_on=preprocessing.copy())
        )
        answer_dependencies.append("calculator")

    if tier is None:
        tier = _answer_tier(difficulty, settings)
    nodes.append(PlanNode("llm", "llm", {"tier": tier}, answer_dependencies))
    if verify is None:
        verify = not estimator_output.merged_routes and (
            estimator_output.risk == "high"
            or difficulty >= settings.verifier_min_difficulty
        )
    if verify:
        nodes.append(
            PlanNode(
                "verifier",
                "verifier",
                {"tier": settings.verifier_tier},
                ["llm", *answer_dependencies],
            )
        )

    base_budget = settings.risk_budgets[estimator_output.risk]
    multiplier = 1.0 + difficulty * settings.difficulty_budget_scale
    budget = BudgetSpec(
        max_cost=base_budget.max_cost * multiplier,
        max_latency_s=base_budget.max_latency_s * multiplier,
        max_escalations=base_budget.max_escalations,
        budget_excludes_backoff=settings.budget_excludes_backoff,
    )
    return ExecutionPlan(nodes, budget)


def format_plan(plan: ExecutionPlan) -> str:
    """Return the plan as readable JSON suitable for printing."""
    return json.dumps(asdict(plan), indent=2, allow_nan=False)


def _answer_tier(difficulty: float, settings: PlannerSettings) -> str:
    if settings.allow_large_answer_tier and difficulty >= settings.large_min_difficulty:
        return "large"
    if difficulty >= settings.medium_min_difficulty:
        return "medium"
    return "small"


def _threshold(settings: dict[str, object], name: str) -> float:
    threshold = read_score(settings[name])
    if threshold is None:
        raise ConfigError(f"{name} must be in [0, 1]")
    return threshold


def _read_budget(
    value: object, risk: Risk, budget_excludes_backoff: bool
) -> BudgetSpec:
    location = f"risk_budgets.{risk}"
    entries = _require_fields(
        value, ("max_cost", "max_latency_s", "max_escalations"), location
    )
    return BudgetSpec(
        max_cost=_read_number(entries["max_cost"], f"{location}.max_cost"),
        max_latency_s=_read_number(
            entries["max_latency_s"], f"{location}.max_latency_s"
        ),
        max_escalations=_read_integer(
            entries["max_escalations"], f"{location}.max_escalations", minimum=0
        ),
        budget_excludes_backoff=budget_excludes_backoff,
    )


def _read_number(value: object, location: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 <= value <= float_info.max
    ):
        raise ConfigError(f"{location} must be a finite non-negative number")
    return float(value)


def _read_integer(value: object, location: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigError(f"{location} must be an integer of at least {minimum}")
    return value


def _read_confidence_settings(value: object) -> ConfidenceSettings:
    entries = _require_fields(
        value,
        ("weights", "thresholds", "samples", "temperature"),
        "confidence",
        ("gate_low_risk_samples",),
    )
    weights_data = _require_fields(entries["weights"], SIGNALS, "confidence.weights")
    weights = {name: _threshold(weights_data, name) for name in SIGNALS}
    if not any(weights.values()):
        raise ConfigError("At least one confidence weight must be positive")
    thresholds_data = _require_fields(
        entries["thresholds"], RISKS, "confidence.thresholds"
    )
    samples = _read_integer(entries["samples"], "confidence.samples", minimum=0)
    temperature = _read_number(entries["temperature"], "confidence.temperature")
    if temperature > 2 or (samples and temperature == 0):
        raise ConfigError("confidence.temperature must be in (0, 2] when sampling")
    gate_low_risk_samples = entries.get("gate_low_risk_samples", False)
    if not isinstance(gate_low_risk_samples, bool):
        raise ConfigError("confidence.gate_low_risk_samples must be a boolean")
    return ConfidenceSettings(
        weights=weights,
        thresholds={risk: _threshold(thresholds_data, risk) for risk in RISKS},
        samples=samples,
        temperature=temperature,
        gate_low_risk_samples=gate_low_risk_samples,
    )
