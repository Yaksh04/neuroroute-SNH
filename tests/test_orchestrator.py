import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from neuroroute.baselines import run_always_large, run_always_small, run_fixed_pipeline
from neuroroute.cache import DiskCache
from neuroroute.config import ModelConfig, ModelRegistry
from neuroroute.estimator import EstimatorOutput
from neuroroute.executor import PassageRetriever
from neuroroute.llm import LLMClient, MockLLMClient
from neuroroute.orchestrator import Orchestrator
from neuroroute.planner import load_settings
from neuroroute.types import BudgetSpec, CallRecord, RunTrace


@dataclass
class FixedEstimator:
    output: EstimatorOutput

    def estimate(self, query: str, attachments: Sequence[str] = ()) -> EstimatorOutput:
        return self.output


@pytest.fixture
def runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Orchestrator:
    monkeypatch.setenv("NEUROROUTE_MOCK", "1")
    registry = ModelRegistry(
        {
            tier: ModelConfig(
                "test", "TEST_BASE_URL", "TEST_API_KEY", f"test-{tier}", 1.0, 2.0
            )
            for tier in ("small", "medium", "large")
        }
    )
    client = LLMClient(registry, DiskCache(tmp_path / "responses.sqlite3"))
    settings = load_settings()
    assert settings.confidence is not None
    settings = replace(
        settings,
        confidence=replace(settings.confidence, samples=0),
        difficulty_budget_scale=0.0,
        risk_budgets={**settings.risk_budgets, "low": BudgetSpec(0.01, 20.0, 4)},
    )
    record = CallRecord("estimator", "test-small", 40, 30, 0.2, 0.0001)
    estimate = EstimatorOutput(0.2, "low", False, False, "text", "Simple", [record])
    retriever = Mock(spec=PassageRetriever)
    retriever.retrieve.return_value = [("Evidence", 0.7, "doc")]
    return Orchestrator(client, settings, FixedEstimator(estimate), retriever)


def _answer(text: str, confidence: float, tokens: int = 10) -> tuple[str, int, int]:
    return json.dumps({"answer": text, "confidence": confidence}), tokens, tokens


def _mock_replies(
    monkeypatch: pytest.MonkeyPatch, *replies: tuple[str, int, int]
) -> None:
    responses = iter(replies)
    monkeypatch.setattr(MockLLMClient, "complete", lambda *_args: next(responses))


def test_stops_at_risk_threshold_and_counts_estimator(
    runtime: Orchestrator, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_replies(monkeypatch, _answer("Paris", 0.95))
    trace = runtime.run_query("What is the capital of France?")

    assert trace.stop_reason == "confidence_threshold"
    assert not trace.low_confidence and trace.final_answer == "Paris"
    assert trace.confidence == pytest.approx(0.95)
    assert trace.escalations == 0 and len(trace.attempts) == 1
    assert [call.node for call in trace.records] == ["estimator", "llm"]
    assert trace.totals.cost_usd == pytest.approx(0.00013)
    assert trace.totals.latency_s >= 0.2


def test_escalates_retrieval_then_tiers_then_verifier(
    runtime: Orchestrator, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = runtime.settings
    assert settings.confidence is not None
    runtime = replace(
        runtime,
        settings=replace(
            settings,
            confidence=replace(
                settings.confidence,
                thresholds={**settings.confidence.thresholds, "low": 0.95},
            ),
        ),
    )
    _mock_replies(
        monkeypatch,
        _answer("First", 0.2),
        _answer("Second", 0.3),
        _answer("Third", 0.4),
        _answer("Fourth", 1.0),
        ('{"verdict":"supports","confidence":1}', 10, 10),
    )
    trace = runtime.run_query("A question needing correction")

    assert trace.stop_reason == "confidence_threshold"
    assert trace.final_answer == "Fourth" and trace.escalations == 4
    assert [attempt.escalation for attempt in trace.attempts] == [
        None,
        "add_retrieval",
        "upgrade_model",
        "upgrade_model",
        "add_verifier",
    ]
    assert [
        attempt.node_results["llm"].records[0].model for attempt in trace.attempts
    ] == [
        "test-small",
        "test-small",
        "test-medium",
        "test-large",
        "test-large",
    ]
    assert trace.attempts[-1].signals["verifier"] == 1.0
    assert trace.attempts[-1].node_results["llm"].records[0].cached
    assert trace.totals.cost_usd == pytest.approx(0.00025)


def test_budget_exhaustion_returns_earlier_best_answer_as_low_confidence(
    runtime: Orchestrator, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = runtime.settings
    runtime = replace(
        runtime,
        settings=replace(
            settings,
            risk_budgets={**settings.risk_budgets, "low": BudgetSpec(0.00015, 20.0, 4)},
        ),
    )
    _mock_replies(
        monkeypatch,
        _answer("Earlier answer", 0.6),
        _answer("Weaker answer", 0.1, tokens=100),
    )
    trace = runtime.run_query("A question needing correction")

    assert trace.stop_reason == "max_cost"
    assert trace.low_confidence and trace.final_answer == "Earlier answer"
    assert trace.answer_attempt == 0 and trace.escalations == 1
    assert trace.totals.cost_usd == pytest.approx(0.00043)


def test_estimator_latency_can_exhaust_budget_before_generation(
    runtime: Orchestrator,
) -> None:
    settings = runtime.settings
    runtime = replace(
        runtime,
        settings=replace(
            settings,
            risk_budgets={**settings.risk_budgets, "low": BudgetSpec(0.01, 0.1, 4)},
        ),
    )
    trace = runtime.run_query("An easy question")

    assert trace.stop_reason == "max_latency_s"
    assert trace.low_confidence and trace.final_answer == ""
    assert [record.node for record in trace.records] == ["estimator"]


def test_stops_when_escalation_does_not_change_the_answer(
    runtime: Orchestrator, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_replies(monkeypatch, _answer("Paris.", 0.2), _answer("  PARIS  ", 0.2))
    trace = runtime.run_query("A question needing correction")

    assert trace.stop_reason == "unchanged_answer"
    assert trace.escalations == 1 and trace.low_confidence
    assert trace.attempts[-1].escalation == "add_retrieval"


def test_stops_at_max_escalations(
    runtime: Orchestrator, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = runtime.settings
    runtime = replace(
        runtime,
        settings=replace(
            settings,
            risk_budgets={**settings.risk_budgets, "low": BudgetSpec(0.01, 20.0, 1)},
        ),
    )
    _mock_replies(monkeypatch, _answer("First", 0.2), _answer("Second", 0.3))
    trace = runtime.run_query("A question needing correction")

    assert trace.stop_reason == "max_escalations"
    assert trace.escalations == 1 and trace.low_confidence
    assert trace.final_answer == "Second"


@pytest.mark.parametrize(("difficulty", "sample_count"), [(0.2, 2), (0.5, 2), (0.9, 0)])
def test_cheap_tiers_use_fresh_consistency_samples_only(
    runtime: Orchestrator,
    monkeypatch: pytest.MonkeyPatch,
    difficulty: float,
    sample_count: int,
) -> None:
    settings = runtime.settings
    assert settings.confidence is not None
    runtime = replace(
        runtime,
        estimator=FixedEstimator(
            EstimatorOutput(difficulty, "low", False, False, "text", "Test")
        ),
        settings=replace(settings, confidence=replace(settings.confidence, samples=2)),
    )
    if sample_count:
        _mock_replies(
            monkeypatch,
            _answer("Paris", 1.0),
            _answer("PARIS.", 1.0),
            _answer("Lyon", 1.0),
        )
    else:
        _mock_replies(
            monkeypatch,
            _answer("Paris", 1.0),
            ('{"verdict":"supports","confidence":1}', 10, 10),
        )
    trace = runtime.run_query("What is the capital of France?")

    samples = [record for record in trace.records if record.node.startswith("sample_")]
    assert len(samples) == sample_count and all(not sample.cached for sample in samples)
    assert trace.attempts[0].signals["self_consistency"] == (
        0.5 if sample_count else None
    )
    assert trace.stop_reason == "confidence_threshold"
    assert trace.totals.cost_usd == pytest.approx(0.00009 if sample_count else 0.00006)


@pytest.mark.parametrize(
    ("baseline", "expected_nodes", "model"),
    [
        (run_always_small, ["llm"], "test-small"),
        (run_always_large, ["llm"], "test-large"),
        (run_fixed_pipeline, ["retriever", "llm"], "test-medium"),
    ],
)
def test_fixed_baselines_use_the_same_accounting(
    runtime: Orchestrator,
    monkeypatch: pytest.MonkeyPatch,
    baseline: Callable[..., RunTrace],
    expected_nodes: list[str],
    model: str,
) -> None:
    _mock_replies(monkeypatch, _answer("Paris", 0.9))
    trace = baseline("What is the capital of France?", runtime=runtime)

    assert trace.stop_reason == "completed" and trace.escalations == 0
    assert list(trace.node_results) == expected_nodes
    assert trace.final_answer == "Paris" and len(trace.attempts) == 1
    assert trace.estimate is None
    assert [record.model for record in trace.records] == [model]
    assert trace.totals.cost_usd == pytest.approx(0.00003)
