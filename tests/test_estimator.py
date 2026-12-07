import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import httpx
import pytest
from openai import APIConnectionError, OpenAI

from neuroroute import llm
from neuroroute.cache import DiskCache
from neuroroute.config import ModelConfig, ModelRegistry
from neuroroute.estimator import Estimator
from neuroroute.estimator.features import extract_features
from neuroroute.estimator.heuristic import HeuristicEstimator
from neuroroute.estimator.prompted import PromptedEstimator
from neuroroute.llm import LLMClient, MockLLMClient

_ESTIMATE = {
    "difficulty": 0.6,
    "risk": "medium",
    "needs_retrieval": True,
    "needs_tool": False,
    "modality": "image",
    "rationale": "The query needs evidence from the attachment and a reference source.",
}


@pytest.fixture
def model() -> ModelConfig:
    return ModelConfig(
        provider="test-provider",
        base_url_env="TEST_BASE_URL",
        api_key_env="TEST_API_KEY",
        model_name="test-small",
        price_in_per_1m=2.0,
        price_out_per_1m=6.0,
        json_mode=False,
    )


@pytest.fixture
def prompted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: ModelConfig
) -> PromptedEstimator:
    monkeypatch.setenv("NEUROROUTE_MOCK", "1")
    return PromptedEstimator(
        LLMClient(
            ModelRegistry({"small": model}), DiskCache(tmp_path / "cache.sqlite3")
        )
    )


def test_extracts_features_and_attachment_modality() -> None:
    query = "Calculate the SUM of 12 and 7."
    features = extract_features(query, ["application/pdf", " IMAGE/PNG ", "audio/wav"])

    assert features.length == len(query)
    assert features.digit_count == 3
    assert features.math_keywords == ("calculate", "sum")
    assert features.question_type == "instruction"
    assert features.has_attachments
    assert features.modality == "image"
    assert extract_features("Transcribe this", ["audio/wav"]).modality == "audio"
    assert extract_features("Read this file", ["application/pdf"]).has_attachments


@pytest.mark.parametrize("date", ["2026-12-05", "12/05/2026"])
def test_dates_in_prose_are_not_math_expressions(date: str) -> None:
    assert not extract_features(f"What happened on {date}?").has_arithmetic
    assert extract_features("What is 18/3?").has_arithmetic
    assert extract_features("What is 18/3.").has_arithmetic


def test_heuristic_prioritizes_lookup_and_calculation_without_calls() -> None:
    estimator: Estimator = HeuristicEstimator()
    easy = estimator.estimate("What is a triangle?")
    harder = estimator.estimate(
        "Which source gives the current value? Calculate 18/3.", ["audio/wav"]
    )
    high_risk = estimator.estimate("What dosage is specified for this prescription?")

    assert easy.risk == "low" and easy.modality == "text"
    assert not easy.needs_retrieval and not easy.needs_tool
    assert harder.needs_retrieval and harder.needs_tool and harder.modality == "audio"
    assert 0 <= easy.difficulty < harder.difficulty <= 1
    assert high_risk.risk == "high"
    assert easy.records == harder.records == high_risk.records == []


def test_prompted_uses_strict_small_schema_and_records_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: ModelConfig
) -> None:
    monkeypatch.setenv("NEUROROUTE_MOCK", "0")
    model = replace(model, base_url="https://provider.invalid/v1", api_key="test-key")
    calls: list[dict[str, object]] = []
    ticks = iter((5.0, 5.0625, 5.1875, 5.25))
    monkeypatch.setattr(llm, "perf_counter", lambda: next(ticks))

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "test-estimate",
                "model": model.model_name,
                "object": "chat.completion",
                "created": 0,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(_ESTIMATE),
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 10,
                    "total_tokens": 30,
                },
            },
        )

    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(
        llm, "OpenAI", partial(OpenAI, http_client=httpx.Client(transport=transport))
    )
    client = LLMClient(
        ModelRegistry({"small": model}), DiskCache(tmp_path / "cache.sqlite3")
    )
    estimator: Estimator = PromptedEstimator(client)
    query = "What do the signs mean?"
    result = estimator.estimate(query, ["image/png"])

    (request,) = calls
    assert request["model"] == model.model_name
    output_format = request["response_format"]
    assert isinstance(output_format, dict) and output_format["type"] == "json_schema"
    assert output_format["json_schema"]["strict"] is True
    schema = output_format["json_schema"]["schema"]
    assert set(schema["required"]) == set(schema["properties"]) == set(_ESTIMATE)
    assert schema["additionalProperties"] is False
    messages = request["messages"]
    assert isinstance(messages, list)
    inputs = json.loads(messages[1]["content"])
    assert inputs["query"] == query and inputs["features"]["modality"] == "image"
    assert result.modality == "image" and result.risk == "medium"
    assert result.difficulty == 0.6 and result.needs_retrieval and not result.needs_tool
    assert result.rationale == _ESTIMATE["rationale"]
    (record,) = result.records
    assert record.node == "estimator" and record.status == "ok"
    assert (record.tokens_in, record.tokens_out) == (20, 10)
    assert record.latency_s == 0.25
    assert record.request_seconds == 0.125
    assert record.cost_usd == pytest.approx(0.0001)


def test_prompted_runs_with_default_mock(prompted: PromptedEstimator) -> None:
    result = prompted.estimate("What is a triangle?")

    assert result.records[0].status == "ok"
    assert result.modality == "text" and 0 <= result.difficulty <= 1


@pytest.mark.parametrize(
    "reply",
    [
        "not JSON",
        json.dumps({**_ESTIMATE, "difficulty": 1.1}),
        json.dumps({**_ESTIMATE, "needs_tool": "false"}),
        json.dumps({**_ESTIMATE, "risk": "unknown"}),
        json.dumps({**_ESTIMATE, "extra": True}),
    ],
)
def test_invalid_prompted_output_keeps_record_and_uses_heuristics(
    prompted: PromptedEstimator, monkeypatch: pytest.MonkeyPatch, reply: str
) -> None:
    monkeypatch.setattr(MockLLMClient, "complete", lambda *_args: (reply, 12, 8))
    query = "Calculate 18/3."
    result = prompted.estimate(query)
    baseline = HeuristicEstimator().estimate(query)

    assert replace(result, records=[], rationale=baseline.rationale) == baseline
    assert result.rationale.startswith("Heuristic fallback")
    (record,) = result.records
    assert record.node == "estimator" and record.status == "parse_failed"
    assert record.raw_failure_text == reply and record.cost_usd > 0


def test_prompted_api_error_preserves_the_attempt(
    prompted: PromptedEstimator, monkeypatch: pytest.MonkeyPatch
) -> None:
    def complete(*_args: object) -> tuple[str, int, int]:
        raise APIConnectionError(
            request=httpx.Request("POST", "https://provider.invalid")
        )

    monkeypatch.setattr(MockLLMClient, "complete", complete)
    result = prompted.estimate("Calculate 18/3.")

    assert result.needs_tool
    (record,) = result.records
    assert record.node == "estimator" and record.status == "api_error"
