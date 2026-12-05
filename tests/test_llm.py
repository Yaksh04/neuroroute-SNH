import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import httpx
import pytest
from openai import BadRequestError, OpenAI
from openai.types.chat import ChatCompletionMessageParam

from neuroroute import llm
from neuroroute.cache import DiskCache
from neuroroute.config import ModelConfig, ModelRegistry, load_config

_MESSAGES: tuple[ChatCompletionMessageParam, ...] = (
    {"role": "user", "content": "Return an answer."},
)


@pytest.fixture
def registry() -> ModelRegistry:
    model = ModelConfig(
        provider="test-provider",
        base_url_env="TEST_BASE_URL",
        api_key_env="TEST_API_KEY",
        model_name="test-model",
        price_in_per_1m=2.0,
        price_out_per_1m=6.0,
    )
    return ModelRegistry({"small": model})


def test_mock_disk_cache_keeps_original_call_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registry: ModelRegistry
) -> None:
    monkeypatch.setenv("NEUROROUTE_MOCK", "1")
    ticks = iter((10.0, 10.25))
    monkeypatch.setattr(llm, "perf_counter", lambda: next(ticks))
    path = tmp_path / "cache" / "responses.sqlite3"

    client = llm.LLMClient(registry, DiskCache(path))
    text, original = client.generate("small", _MESSAGES, 0.0, 64)
    reopened = llm.LLMClient(registry, DiskCache(path))
    cached_text, hit = reopened.generate("small", _MESSAGES, 0, 64)

    assert text == cached_text
    assert original.model == "test-model"
    assert original.tokens_in > 0
    assert 0 < original.tokens_out <= 64
    assert original.latency_s == 0.25
    assert original.status == "ok"
    assert original.cost_usd == pytest.approx(
        (2.0 * original.tokens_in + 6.0 * original.tokens_out) / 1_000_000
    )
    assert not original.cached
    assert hit == replace(original, cached=True)


def test_mock_json_mode_is_deterministic_and_has_a_separate_cache_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("NEUROROUTE_MOCK", raising=False)
    env_path = tmp_path / ".env"
    env_path.write_text("NEUROROUTE_MOCK=1\n", encoding="utf-8")
    registry = load_config(env_path=env_path)
    client = llm.LLMClient(registry, DiskCache(tmp_path / "responses.sqlite3"))
    fresh_client = llm.LLMClient(registry, DiskCache(tmp_path / "other.sqlite3"))

    plain_text, _ = client.generate("small", _MESSAGES, 0.0, 64)
    text, record = client.generate("small", _MESSAGES, 0.0, 64, json_mode=True)
    repeat_text, repeat = fresh_client.generate(
        "small", _MESSAGES, 0.0, 64, json_mode=True
    )

    assert not record.cached
    assert not repeat.cached
    assert json.loads(text)["answer"] != plain_text
    assert (text, record.tokens_in, record.tokens_out) == (
        repeat_text,
        repeat.tokens_in,
        repeat.tokens_out,
    )


@pytest.mark.parametrize(
    ("statuses", "expected_delays", "json_mode"),
    [
        ((429, 503, None, 200), [1, 2, 4], True),
        ((429, 429, 429, 429), [1, 2, 4], True),
        ((401,), [], False),
    ],
)
def test_provider_calls_retry_only_transient_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    registry: ModelRegistry,
    statuses: tuple[int | None, ...],
    expected_delays: list[int],
    json_mode: bool,
) -> None:
    model = replace(
        registry.get_model("small"),
        base_url="https://provider.invalid/v1",
        api_key="test-key",
        reasoning_effort="low",
    )
    registry = ModelRegistry({"small": model})
    cache = DiskCache(tmp_path / "responses.sqlite3")
    monkeypatch.setenv("NEUROROUTE_MOCK", "1")
    llm.LLMClient(registry, cache).generate("small", _MESSAGES, 0.0, 64, json_mode)
    monkeypatch.setenv("NEUROROUTE_MOCK", "0")
    calls = iter(statuses)
    requests: list[httpx.Request] = []
    delays: list[int] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        status = next(calls)
        if status is None:
            raise httpx.ReadTimeout("simulated timeout", request=request)
        if status != 200:
            return httpx.Response(
                status, json={"error": {"message": "simulated error"}}
            )
        return httpx.Response(
            200,
            json={
                "id": "test-completion",
                "model": "test-model",
                "object": "chat.completion",
                "created": 0,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": '{"answer":"ok"}'},
                    }
                ],
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": 7,
                    "total_tokens": 19,
                },
            },
        )

    http_client = httpx.Client(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(llm, "OpenAI", partial(OpenAI, http_client=http_client))
    monkeypatch.setattr(llm, "sleep", delays.append)
    client = llm.LLMClient(registry, cache)

    text, record = client.generate("small", _MESSAGES, 0.0, 64, json_mode)
    if statuses[-1] == 200:
        assert json.loads(text) == {"answer": "ok"}
        assert record.status == "ok"
        assert record.finish_reason == "stop"
        assert (record.tokens_in, record.tokens_out) == (12, 7)
        assert record.cost_usd == pytest.approx(0.000066)
        assert not record.cached
    else:
        assert text == ""
        assert record.status == "api_error"
        assert record.status_code == statuses[-1]
        assert (record.tokens_in, record.tokens_out) == (None, None)

    assert len(requests) == len(statuses)
    assert delays == expected_delays
    assert str(requests[0].url) == "https://provider.invalid/v1/chat/completions"
    assert requests[0].headers["Authorization"] == "Bearer test-key"
    body = json.loads(requests[0].content)
    assert body["model"] == "test-model"
    assert body["messages"] == list(_MESSAGES)
    assert body["temperature"] == 0.0
    assert body["max_tokens"] == 64
    assert body["reasoning_effort"] == "low"
    assert body.get("response_format") == (
        {"type": "json_object"} if json_mode else None
    )


@pytest.mark.parametrize("with_metadata", [False, True])
def test_groq_json_validation_failure_keeps_available_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    registry: ModelRegistry,
    with_metadata: bool,
) -> None:
    monkeypatch.setenv("NEUROROUTE_MOCK", "1")
    raw = '{"answer":"cut off'
    details = {"code": "json_validate_failed", "failed_generation": raw}
    payload: dict[str, object] = {"error": details}
    if with_metadata:
        payload.update(
            usage={"prompt_tokens": 18, "completion_tokens": 64}, finish_reason="length"
        )
    response = httpx.Response(
        400, json=payload, request=httpx.Request("POST", "https://provider.invalid/v1")
    )
    counts = iter((0.0, 0.5, 1.0, 1.25))
    monkeypatch.setattr(llm, "perf_counter", lambda: next(counts))
    replies = iter(
        (BadRequestError("simulated failure", response=response, body=details), None)
    )

    def complete(*_args: object) -> tuple[str, int, int]:
        error = next(replies)
        if error is not None:
            raise error
        return '{"answer":"Paris","confidence":0.9}', 14, 11

    monkeypatch.setattr(llm.MockLLMClient, "complete", complete)
    client = llm.LLMClient(registry, DiskCache(tmp_path / "responses.sqlite3"))
    text, failed = client.generate("small", _MESSAGES, 0.0, 64, json_mode=True)
    _, fresh = client.generate("small", _MESSAGES, 0.0, 64, json_mode=True)

    assert text == failed.raw_failure_text == raw
    assert failed.status == "parse_failed"
    assert failed.error_code == "json_validate_failed"
    assert failed.status_code == 400
    assert failed.latency_s == 0.5
    assert failed.finish_reason == ("length" if with_metadata else None)
    assert (failed.tokens_in, failed.tokens_out) == (
        (18, 64) if with_metadata else (None, None)
    )
    assert failed.cost_usd == pytest.approx(0.00042 if with_metadata else 0.0)
    assert fresh.status == "ok" and not fresh.cached
