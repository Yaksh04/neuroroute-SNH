import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import yaml

from neuroroute.config import ConfigError
from neuroroute.estimator import EstimatorOutput
from neuroroute.planner import (
    PlannerSettings,
    format_plan,
    generate_plan,
    load_settings,
)
from neuroroute.types import BudgetSpec

_EASY = EstimatorOutput(0.2, "low", False, False, "text", "Simple question")


@pytest.fixture
def settings() -> PlannerSettings:
    return PlannerSettings(
        medium_min_difficulty=0.35,
        large_min_difficulty=0.75,
        verifier_min_difficulty=0.65,
        verifier_tier="large",
        retrieval_k=4,
        difficulty_budget_scale=0.5,
        risk_budgets={
            "low": BudgetSpec(0.01, 10.0, 1),
            "medium": BudgetSpec(0.02, 20.0, 1),
            "high": BudgetSpec(0.03, 30.0, 2),
        },
    )


@pytest.mark.parametrize(
    ("difficulty", "tier", "with_verifier"),
    [
        (0.1, "small", False),
        (0.35, "medium", False),
        (0.65, "medium", True),
        (0.75, "large", True),
    ],
)
def test_difficulty_selects_tier_and_verifier_independently(
    settings: PlannerSettings, difficulty: float, tier: str, with_verifier: bool
) -> None:
    plan = generate_plan(replace(_EASY, difficulty=difficulty), settings)

    assert plan.nodes[0].params == {"tier": tier}
    assert plan.nodes[0].depends_on == []
    assert [node.type for node in plan.nodes] == (
        ["llm", "verifier"] if with_verifier else ["llm"]
    )


@pytest.mark.parametrize(
    ("retrieval", "tool", "deps"),
    [
        (False, False, []),
        (True, False, ["retriever"]),
        (False, True, ["calculator"]),
        (True, True, ["retriever", "calculator"]),
    ],
)
def test_support_nodes_are_independent(
    settings: PlannerSettings, retrieval: bool, tool: bool, deps: list[str]
) -> None:
    plan = generate_plan(
        replace(_EASY, needs_retrieval=retrieval, needs_tool=tool), settings
    )

    assert [node.id for node in plan.nodes] == [*deps, "llm"]
    assert all(not node.depends_on for node in plan.nodes[:-1])
    assert plan.nodes[-1].depends_on == deps
    assert plan.nodes[-1].params == {"tier": "small"}


def test_high_risk_adds_verification_and_budget_without_changing_answer_tier(
    settings: PlannerSettings,
) -> None:
    plan = generate_plan(
        replace(
            _EASY, risk="high", needs_retrieval=True, needs_tool=True, modality="audio"
        ),
        settings,
    )
    steps = {step.id: step for step in plan.nodes}

    assert steps["asr"].params == {"placeholder": True}
    assert steps["retriever"].params == {"k": 4}
    assert steps["retriever"].depends_on == steps["calculator"].depends_on == ["asr"]
    assert steps["llm"].params == {"tier": "small"}
    assert steps["verifier"].depends_on == ["llm", "asr", "retriever", "calculator"]
    assert plan.budget.max_cost == pytest.approx(0.033)
    assert plan.budget.max_latency_s == pytest.approx(33.0)
    assert plan.budget.max_escalations == 2
    easy_plan = generate_plan(_EASY, settings)
    harder_plan = generate_plan(replace(_EASY, difficulty=0.6), settings)
    assert (
        easy_plan.budget.max_cost < harder_plan.budget.max_cost < plan.budget.max_cost
    )


def test_format_plan_includes_vision_placeholder(settings: PlannerSettings) -> None:
    plan = generate_plan(replace(_EASY, modality="image"), settings)
    formatted = format_plan(plan)

    assert json.loads(formatted) == asdict(plan)
    assert '\n  "nodes"' in formatted
    assert plan.nodes[0].id == "vision"
    assert plan.nodes[1].depends_on == ["vision"]


def test_settings_file_limits_large_to_explicit_roles() -> None:
    settings = load_settings()
    assert settings.allow_large_answer_tier is False
    hard = replace(_EASY, difficulty=0.95)
    plan = generate_plan(hard, settings)
    assert [node.params["tier"] for node in plan.nodes] == ["medium", "large"]
    assert [
        node.params["tier"]
        for node in generate_plan(hard, replace(settings, verifier_tier="medium")).nodes
    ] == ["medium", "medium"]
    assert (
        generate_plan(_EASY, settings, tier="large", verify=False)
        .nodes[0]
        .params["tier"]
        == "large"
    )


def test_settings_file_controls_thresholds(tmp_path: Path) -> None:
    raw = yaml.safe_load(Path("config/settings.yaml").read_text(encoding="utf-8"))
    raw["medium_min_difficulty"] = 0.1
    raw["retry_max_tokens_multiplier"] = 1.75
    raw["retrieval_min_score"] = 0.25
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    settings = load_settings(path)
    plan = generate_plan(_EASY, settings)

    assert plan.nodes[0].params == {"tier": "medium"}
    assert settings.retry_max_tokens_multiplier == 1.75
    assert settings.retrieval_min_score == 0.25
    raw["allow_large_answer_tier"] = "false"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="allow_large_answer_tier must be a boolean"):
        load_settings(path)
    raw["allow_large_answer_tier"] = True
    raw["risk_budgets"]["low"]["max_escalations"] = True
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match=r"risk_budgets\.low\.max_escalations"):
        load_settings(path)


def test_settings_budget_excludes_backoff_defaults_to_true_and_rejects_non_booleans(
    tmp_path: Path,
) -> None:
    raw = yaml.safe_load(Path("config/settings.yaml").read_text(encoding="utf-8"))
    raw.pop("budget_excludes_backoff", None)
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    default = load_settings(path)
    assert default.budget_excludes_backoff is True
    assert generate_plan(_EASY, default).budget.budget_excludes_backoff is True

    raw["budget_excludes_backoff"] = False
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    explicit = load_settings(path)
    assert explicit.budget_excludes_backoff is False
    assert explicit.risk_budgets["low"].budget_excludes_backoff is False
    assert generate_plan(_EASY, explicit).budget.budget_excludes_backoff is False

    raw["budget_excludes_backoff"] = "false"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="budget_excludes_backoff must be a boolean"):
        load_settings(path)
