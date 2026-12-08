from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from bench._jsonl import read_rows
from bench.build_dataset import BenchmarkItem
from bench.run_bench import run_benchmark
from neuroroute.cache import DiskCache
from neuroroute.config import load_config
from neuroroute.estimator.base import MERGED_ROUTES, ROUTES, RouteClass
from neuroroute.estimator.fast import FastEstimator
from neuroroute.estimator.prompted import PromptedEstimator
from neuroroute.llm import LLMClient, MockLLMClient
from neuroroute.orchestrator import Orchestrator
from neuroroute.planner import load_settings
from neuroroute.retriever import Retriever


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LLMClient:
    monkeypatch.setenv("NEUROROUTE_MOCK", "1")
    return LLMClient(
        load_config(env_path=tmp_path / ".env"),
        DiskCache(tmp_path / "responses.sqlite3"),
    )


def _classifier(probabilities: list[float]) -> Mock:
    classifier = Mock(classes_=np.asarray(ROUTES))
    classifier.predict_proba.return_value = np.asarray([probabilities])
    return classifier


def _embedder() -> Mock:
    retriever = Mock(spec=Retriever)
    retriever.embed_queries.return_value = np.zeros((1, 4), dtype=np.float32)
    retriever.retrieve.return_value = [("Paris is the capital.", 0.9, "doc")]
    return retriever


@pytest.mark.parametrize(
    ("route", "retrieval", "risk"),
    [
        ("direct_small", False, "low"),
        ("rag_medium", True, "medium"),
        ("hard_verify", True, "high"),
    ],
)
def test_confident_route_uses_local_features_without_fallback(
    route: RouteClass, retrieval: bool, risk: str
) -> None:
    classifier = _classifier([0.8 if name == route else 0.1 for name in ROUTES])
    embedder, fallback = _embedder(), Mock()
    estimator = FastEstimator(
        classifier, embedder, fallback, replace(load_settings(), fallback_threshold=0.7)
    )
    result = estimator.estimate("Calculate 7 + 8", ["image/png"])

    assert result.route == route and result.route_confidence == pytest.approx(0.8)
    assert result.needs_retrieval is retrieval and result.risk == risk
    assert result.needs_tool and result.modality == "image"
    assert not result.fallback_used and result.fallback_cost_usd == 0
    [record] = result.records
    assert record.cost_usd == 0 and record.latency_s > 0 and record.backoff_seconds == 0
    fallback.estimate.assert_not_called()
    embedder.embed_queries.assert_called_once_with(["Calculate 7 + 8"])
    assert classifier.predict_proba.call_args.args[0].shape[1] > 4


def test_low_confidence_fallback_is_logged_and_counts_actual_cost(
    client: LLMClient, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = replace(load_settings(), estimator="fast", fallback_threshold=0.7)
    retriever = _embedder()
    estimator = FastEstimator(
        _classifier([0.4, 0.3, 0.3]), retriever, PromptedEstimator(client), settings
    )
    runtime = Orchestrator(client, settings, estimator, retriever)
    item = BenchmarkItem(
        "item",
        "easy",
        "What is the capital?",
        "Paris",
        "text",
        None,
        "arc_easy",
        "train",
    )
    path = tmp_path / "fallback.jsonl"
    run_benchmark([item], ["neuroroute"], path, {"neuroroute": runtime})

    [row] = read_rows(path)
    assert row["estimator"] == "fast" and row["estimator_used"] == "prompted"
    assert (
        row["estimate"]["route_confidence"] == 0.4 and row["estimate"]["fallback_used"]
    )
    local, prompted = row["calls"][:2]
    assert local["cost_usd"] == 0 and local["latency_s"] > 0
    assert (
        prompted["cost_usd"]
        == row["estimate"]["fallback_cost_usd"]
        == row["estimator_cost_usd"]
        > 0
    )
    assert row["estimator_latency_s"] >= local["latency_s"] + prompted["latency_s"]
    assert "1/1 (100.0%)" in capsys.readouterr().out
    cached = estimator.estimate(item.question)
    assert (
        cached.fallback_used
        and cached.fallback_cost_usd == 0
        and cached.records[1].cached
    )


def test_fast_estimator_and_retrieval_share_one_loaded_index(
    client: LLMClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    retriever = _embedder()
    load = Mock(return_value=retriever)
    monkeypatch.setattr(Retriever, "load", load)
    monkeypatch.setattr(
        "neuroroute.estimator.fast.joblib.load",
        Mock(return_value=_classifier([0.05, 0.9, 0.05])),
    )
    runtime = Orchestrator(
        client, replace(load_settings(), estimator="fast", fallback_threshold=0.7)
    )
    first = runtime.run_query("First question")
    second = runtime.run_query("Second question")

    load.assert_called_once()
    assert (
        retriever.embed_queries.call_count == 2 and retriever.retrieve.call_count >= 2
    )
    assert first.estimate is not None and second.estimate is not None
    assert first.estimate.route == second.estimate.route == "rag_medium"
    assert first.totals.estimator_cost_usd == second.totals.estimator_cost_usd == 0


@pytest.mark.parametrize(
    ("query", "confidence", "reason"),
    [
        ("What is the capital?", 0.99, None),
        ("What is the capital?", 0.25, "low_confidence"),
        ("What dosage does the prescription specify?", 0.99, "verification_required"),
    ],
)
def test_merged_route_defers_verification_to_escalation(
    client: LLMClient,
    monkeypatch: pytest.MonkeyPatch,
    query: str,
    confidence: float,
    reason: str | None,
) -> None:
    settings = load_settings()
    assert settings.confidence is not None
    settings = replace(
        settings,
        estimator="fast",
        fallback_threshold=0.7,
        confidence=replace(settings.confidence, samples=0),
    )
    retriever = _embedder()
    classifier = Mock(classes_=np.asarray(MERGED_ROUTES))
    classifier.predict_proba.return_value = np.asarray([[0.1, 0.9]])
    estimator = FastEstimator(classifier, retriever, Mock(), settings)

    def complete(_mock, _key, messages, _max_tokens, _json_mode):
        if '"verdict"' in messages[0]["content"]:
            return '{"verdict":"supports","confidence":1}', 6, 6
        return f'{{"answer":"Paris","confidence":{confidence}}}', 6, 6

    monkeypatch.setattr(MockLLMClient, "complete", complete)
    trace = Orchestrator(client, settings, estimator, retriever).run_query(query)

    assert (
        trace.estimate is not None
        and trace.estimate.needs_retrieval
        and trace.estimate.merged_routes
    )
    assert trace.estimate.route == "needs_retrieval"
    first = trace.attempts[0]
    assert "verifier" not in first.node_results
    assert first.failure_reason == reason
    if reason is None:
        assert len(trace.attempts) == 1
    else:
        assert first.next_rung == "add_verifier"
        assert trace.attempts[1].node_results["verifier"].output == "supports"
