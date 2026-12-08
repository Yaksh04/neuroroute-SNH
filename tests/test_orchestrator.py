import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from math import ceil
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from openai import BadRequestError

from neuroroute import executor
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
    monkeypatch: pytest.MonkeyPatch, *replies: tuple[str, int, int] | BadRequestError
) -> Mock:
    responses = iter(replies)
    complete = Mock(side_effect=responses)
    monkeypatch.setattr(MockLLMClient, "complete", complete)
    return complete


def _provider_error(code: str, *, truncated: bool = False) -> BadRequestError:
    details = {"code": code, "failed_generation": '{"answer":"cut off'}
    payload: dict[str, object] = {"error": details}
    if truncated:
        payload["finish_reason"] = "length"
    response = httpx.Response(
        400, json=payload, request=httpx.Request("POST", "https://provider.invalid/v1")
    )
    return BadRequestError("simulated failure", response=response, body=details)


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
    assert trace.totals.estimator_cost_usd == pytest.approx(0.0001)
    assert trace.totals.estimator_latency_s == pytest.approx(0.2)
    assert trace.attempts[0].failure_reason is None


def test_low_confidence_adds_relevant_retrieval_only_once(
    runtime: Orchestrator, monkeypatch: pytest.MonkeyPatch
) -> None:
    complete = _mock_replies(
        monkeypatch,
        _answer("First", 0.2),
        _answer("Second", 0.3),
        _answer("Third", 0.95),
    )
    trace = runtime.run_query("A question needing relevant passages")

    assert trace.stop_reason == "confidence_threshold"
    assert trace.final_answer == "Third" and trace.escalations == 2
    assert [attempt.escalation for attempt in trace.attempts] == [
        None,
        "add_retrieval",
        "upgrade_model",
    ]
    assert [attempt.next_rung for attempt in trace.attempts] == [
        "add_retrieval",
        "upgrade_model",
        None,
    ]
    assert [attempt.failure_reason for attempt in trace.attempts] == [
        "low_confidence",
        "low_confidence",
        None,
    ]
    assert all(
        list(attempt.node_results) == ["retriever", "llm"]
        for attempt in trace.attempts[1:]
    )
    assert trace.attempts[0].retrieval_probe_score == pytest.approx(0.7)
    assert "Evidence" in complete.call_args_list[1].args[1][-1]["content"]
    runtime.retriever.retrieve.assert_called_once()
    assert trace.totals.estimator_cost_usd == pytest.approx(0.0001)
    assert trace.totals.estimator_latency_s == pytest.approx(0.2)
    assert trace.totals.cost_usd == pytest.approx(0.00019)


@pytest.mark.parametrize("score", [0.1, 0.45, None])
@pytest.mark.parametrize("allow_large", [False, True])
def test_low_confidence_skips_irrelevant_retrieval(
    runtime: Orchestrator,
    monkeypatch: pytest.MonkeyPatch,
    score: float | None,
    allow_large: bool,
) -> None:
    runtime = replace(
        runtime, settings=replace(runtime.settings, allow_large_answer_tier=allow_large)
    )
    runtime.retriever.retrieve.return_value = (
        [] if score is None else [("Irrelevant", score, "doc")]
    )
    _mock_replies(
        monkeypatch,
        _answer("First", 0.2),
        _answer("Second", 0.3),
        _answer("Third", 0.95),
    )
    trace = runtime.run_query("A question without relevant passages")

    assert trace.attempts[0].retrieval_probe_score == score
    assert [attempt.next_rung for attempt in trace.attempts] == ["upgrade_model"] * (
        2 if allow_large else 1
    ) + [None]
    assert all("retriever" not in attempt.node_results for attempt in trace.attempts)
    assert trace.node_results["llm"].records[0].model == (
        "test-large" if allow_large else "test-medium"
    )
    assert trace.stop_reason == (
        "confidence_threshold" if allow_large else "no_escalation_available"
    )
    runtime.retriever.retrieve.assert_called_once()


@pytest.mark.parametrize("failure", ["length_truncated", "parse_failed"])
def test_token_failure_raises_cap_once_per_tier_then_upgrades(
    runtime: Orchestrator, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    runtime = replace(
        runtime,
        settings=replace(
            runtime.settings,
            retry_max_tokens_multiplier=1.5,
            allow_large_answer_tier=True,
        ),
    )
    error = _provider_error(
        "json_validate_failed", truncated=failure == "length_truncated"
    )
    complete = _mock_replies(monkeypatch, *([error] * 8), _answer("Recovered", 0.95))
    trace = runtime.run_query("A question that needs more output tokens")

    default_cap = runtime.client.get_model("small").max_tokens
    raised_cap = ceil(default_cap * 1.5)
    assert [call.args[2] for call in complete.call_args_list] == [
        default_cap,
        default_cap,
        raised_cap,
        raised_cap,
        default_cap,
        default_cap,
        raised_cap,
        raised_cap,
        default_cap,
    ]
    assert [attempt.failure_reason for attempt in trace.attempts] == [failure] * 4 + [
        None
    ]
    assert [attempt.next_rung for attempt in trace.attempts] == [
        "increase_max_tokens",
        "upgrade_model",
        "increase_max_tokens",
        "upgrade_model",
        None,
    ]
    assert [
        attempt.node_results["llm"].records[0].model for attempt in trace.attempts
    ] == ["test-small", "test-small", "test-medium", "test-medium", "test-large"]
    assert (
        trace.final_answer == "Recovered"
        and trace.stop_reason == "confidence_threshold"
    )
    runtime.retriever.retrieve.assert_not_called()


def test_api_error_upgrades_directly(
    runtime: Orchestrator, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_replies(
        monkeypatch,
        _provider_error("invalid_request_error"),
        _answer("Recovered", 0.95),
    )
    trace = runtime.run_query("A question with a provider error")

    assert trace.attempts[0].failure_reason == "api_error"
    assert trace.attempts[0].next_rung == "upgrade_model"
    assert trace.node_results["llm"].records[0].model == "test-medium"
    assert trace.final_answer == "Recovered"
    runtime.retriever.retrieve.assert_not_called()


def test_verifier_parse_failure_raises_the_verifiers_cap(
    runtime: Orchestrator, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = replace(
        runtime, settings=replace(runtime.settings, verifier_min_difficulty=0.1)
    )
    complete = _mock_replies(
        monkeypatch,
        _answer("Correct", 0.9),
        _provider_error("json_validate_failed"),
        ('{"verdict":"supports","confidence":1}', 10, 10),
    )
    trace = runtime.run_query("Check an answer with the verifier")

    assert trace.attempts[0].failure_reason == "parse_failed"
    assert trace.attempts[0].next_rung == "increase_max_tokens"
    cap = runtime.client.get_model("large").max_tokens
    assert [call.args[2] for call in complete.call_args_list[1:]] == [cap, cap * 2]
    assert trace.node_results["llm"].records[0].cached
    assert trace.stop_reason == "confidence_threshold"


def test_verifier_contradiction_upgrades_even_above_threshold(
    runtime: Orchestrator, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = runtime.settings
    assert settings.confidence is not None
    runtime = replace(
        runtime,
        settings=replace(
            settings,
            verifier_min_difficulty=0.1,
            confidence=replace(
                settings.confidence,
                thresholds={**settings.confidence.thresholds, "low": 0.4},
            ),
        ),
    )
    _mock_replies(
        monkeypatch,
        _answer("Wrong", 1.0),
        ('{"verdict":"contradicts","confidence":1}', 10, 10),
        _answer("Correct", 0.75),
        ('{"verdict":"supports","confidence":1}', 10, 10),
    )
    trace = runtime.run_query("A question with a contradicted answer")

    assert trace.attempts[0].confidence > 0.4
    assert trace.attempts[0].failure_reason == "verifier_contradicts"
    assert trace.attempts[0].next_rung == "upgrade_model"
    assert trace.stop_reason == "confidence_threshold"
    assert trace.node_results["llm"].records[0].model == "test-medium"
    assert trace.final_answer == "Correct"
    runtime.retriever.retrieve.assert_not_called()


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


def test_retrieval_probe_can_exhaust_latency_budget(
    runtime: Orchestrator, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = runtime.settings
    runtime = replace(
        runtime,
        settings=replace(
            settings,
            risk_budgets={**settings.risk_budgets, "low": BudgetSpec(0.01, 0.5, 4)},
        ),
    )
    times = iter((0.0, 0.01, 1.0, 2.0))
    monkeypatch.setattr(executor, "perf_counter", lambda: next(times))
    _mock_replies(monkeypatch, _answer("Best so far", 0.2))
    trace = runtime.run_query("A question that could use relevant passages")

    assert trace.stop_reason == "max_latency_s"
    assert trace.escalations == 0 and trace.final_answer == "Best so far"
    assert trace.attempts[0].next_rung is None and trace.low_confidence
    assert trace.totals.latency_s >= 1.2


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
        settings=replace(
            settings,
            confidence=replace(
                settings.confidence, samples=2, gate_low_risk_samples=False
            ),
            allow_large_answer_tier=True,
        ),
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
    ("initial_confidence", "expected_samples"), [(0.95, 0), (0.65, 1)]
)
def test_low_risk_sampling_stops_after_reaching_confidence_threshold(
    runtime: Orchestrator,
    monkeypatch: pytest.MonkeyPatch,
    initial_confidence: float,
    expected_samples: int,
) -> None:
    settings = runtime.settings
    assert settings.confidence is not None
    runtime = replace(
        runtime,
        settings=replace(
            settings,
            confidence=replace(
                settings.confidence, samples=2, gate_low_risk_samples=True
            ),
        ),
    )
    replies = [_answer("Paris", initial_confidence)]
    if expected_samples:
        replies.append(_answer("Paris", 0.95))
    complete = _mock_replies(monkeypatch, *replies)
    trace = runtime.run_query("What is the capital of France?")

    assert complete.call_count == 1 + expected_samples
    assert trace.final_answer == "Paris"
    assert trace.stop_reason == "confidence_threshold"
    assert trace.node_results["sample_2"].extra["skipped"] == "Confidence threshold met"
    assert trace.attempts[0].signals["self_consistency"] == (
        1.0 if expected_samples else None
    )
    assert len(trace.node_metrics) == 1 + expected_samples
    assert trace.totals.cost_usd == pytest.approx(0.00013 + expected_samples * 0.00003)


def test_sampling_gate_keeps_samples_for_medium_risk(
    runtime: Orchestrator, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = runtime.settings
    assert settings.confidence is not None
    runtime = replace(
        runtime,
        estimator=FixedEstimator(
            EstimatorOutput(0.2, "medium", False, False, "text", "Test")
        ),
        settings=replace(
            settings,
            confidence=replace(
                settings.confidence, samples=2, gate_low_risk_samples=True
            ),
        ),
    )
    reply = _answer("Paris", 0.95)
    complete = _mock_replies(monkeypatch, reply, reply, reply)
    trace = runtime.run_query("What is the capital of France?")

    assert complete.call_count == 3
    assert trace.attempts[0].signals["self_consistency"] == 1.0


@pytest.mark.parametrize(("answer_confidence", "verify"), [(0.95, False), (0.72, True)])
def test_conditional_document_review(
    runtime: Orchestrator,
    monkeypatch: pytest.MonkeyPatch,
    answer_confidence: float,
    verify: bool,
) -> None:
    confidence = runtime.settings.confidence
    assert confidence is not None
    estimate = EstimatorOutput(
        0.35,
        "medium",
        True,
        False,
        "text",
        "Test",
        route="rag_medium",
        route_confidence=0.98,
    )
    runtime = replace(
        runtime,
        estimator=FixedEstimator(estimate),
        settings=replace(
            runtime.settings,
            conditional_retrieval_review=True,
            confidence=replace(confidence, samples=0 if verify else 2),
        ),
    )
    replies = [_answer("Paris", answer_confidence)]
    if verify:
        replies.append(('{"verdict":"supports","confidence":1}', 10, 10))
    complete = _mock_replies(monkeypatch, *replies)
    trace = runtime.run_query("Which city is in the passage?")

    assert [step.type for step in trace.attempts[0].plan.nodes[:2]] == [
        "retriever",
        "llm",
    ]
    assert trace.final_answer == "Paris"
    assert trace.stop_reason == "confidence_threshold"
    assert complete.call_count == 1 + verify
    if verify:
        assert trace.attempts[0].next_rung == "add_verifier"
        assert [call.node for call in trace.records if not call.cached] == [
            "llm",
            "verifier",
        ]
    else:
        assert (
            trace.node_results["sample_1"].extra["skipped"]
            == "Confidence threshold met"
        )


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
    assert trace.totals.estimator_cost_usd == trace.totals.estimator_latency_s == 0.0
