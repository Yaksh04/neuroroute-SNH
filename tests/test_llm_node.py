from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from openai import APIConnectionError
from openai.types.chat import ChatCompletionMessageParam

from neuroroute import llm
from neuroroute.cache import DiskCache
from neuroroute.config import ModelRegistry, load_config
from neuroroute.llm import LLMClient, MockLLMClient
from neuroroute.nodes.llm_node import LLMNode, build_llm_nodes


@pytest.fixture
def registry(tmp_path: Path) -> ModelRegistry:
    registry = load_config(env_path=tmp_path / ".env")
    return ModelRegistry(
        {
            tier: replace(registry.get_model(tier), json_mode=tier == "large")
            for tier in ("small", "medium", "large")
        }
    )


@pytest.fixture
def client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registry: ModelRegistry
) -> LLMClient:
    monkeypatch.setenv("NEUROROUTE_MOCK", "1")
    return LLMClient(registry, DiskCache(tmp_path / "responses.sqlite3"))


def test_configured_nodes_return_answers_and_confidence(
    client: LLMClient, registry: ModelRegistry
) -> None:
    nodes = build_llm_nodes(client)
    assert set(nodes) == {"small", "medium", "large"}

    for tier, node in nodes.items():
        result = node.run({"question": "What is the capital of France?"}, {})

        assert result.output.startswith("Mock response ")
        assert result.status == "ok"
        expected: dict[str, object] = {"confidence": 0.75, "json_valid": True}
        if tier == "large":
            expected["reasoning"] = "Mock reasoning."
        assert result.extra == expected
        assert len(result.records) == 1
        assert result.records[0].model == registry.get_model(tier).model_name


def test_node_supplies_system_prompt_and_context_in_json_mode(
    client: LLMClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def complete(
        _mock: MockLLMClient,
        _key: str,
        messages: Sequence[ChatCompletionMessageParam],
        max_tokens: int,
        json_mode: bool,
    ) -> tuple[str, int, int]:
        assert json_mode
        assert max_tokens == client.get_model("large").max_tokens >= 1024
        system, user = messages
        assert system["role"] == "system"
        assert isinstance(system["content"], str)
        assert system["content"].startswith("Answer from the evidence.")
        assert (
            '"reasoning", "answer", and "confidence" keys, in that order'
            in system["content"]
        )
        assert user["role"] == "user"
        assert user["content"] == (
            "Question:\nWhat is the capital of France?\n\nContext passages:\n"
            "Paris is the capital of France.\n\nParis is on the Seine."
        )
        return (
            '{"reasoning":"The passage names Paris.","answer":"Paris.","confidence":0.9}',
            25,
            12,
        )

    monkeypatch.setattr(MockLLMClient, "complete", complete)
    node = LLMNode(client, "large", "Answer from the evidence.")
    result = node.run(
        {"question": "What is the capital of France?"},
        {"passages": ["Paris is the capital of France.", "Paris is on the Seine."]},
    )

    assert result.output == "Paris."
    assert result.extra == {
        "confidence": 0.9,
        "json_valid": True,
        "reasoning": "The passage names Paris.",
    }
    assert result.records[0].tokens_in == 25
    assert result.records[0].tokens_out == 12


@pytest.mark.parametrize(
    "reply",
    [
        "  Paris is the capital of France.  ",
        '{"answer":"Paris.","confidence":',
        '{"answer":"Paris."}',
        '{"answer":"Paris.","confidence":true}',
        '{"answer":"Paris.","confidence":NaN}',
        '{"answer":"Paris.","confidence":1.1}',
        '{"answer":"Paris.","confidence":0.1,"confidence":0.9}',
    ],
)
def test_invalid_json_retries_once_then_returns_no_answer(
    client: LLMClient, monkeypatch: pytest.MonkeyPatch, reply: str
) -> None:
    monkeypatch.setattr(MockLLMClient, "complete", lambda *_args: (reply, 12, 7))
    result = build_llm_nodes(client)["small"].run(
        {"question": "What is the capital?"}, {}
    )

    assert result.output == ""
    assert result.status == "parse_failed"
    assert result.extra == {"confidence": 0.0, "json_valid": False}
    assert [record.status for record in result.records] == [
        "parse_failed",
        "parse_failed",
    ]
    assert [record.raw_failure_text for record in result.records] == [reply, reply]
    assert [record.tokens_out for record in result.records] == [7, 7]


@pytest.mark.parametrize(
    "reply",
    [
        '{"answer":"Paris","confidence":0.9}',
        '{"answer":"Paris","reasoning":"Named in the passage.","confidence":0.9}',
        '{"reasoning":"  ","answer":"Paris","confidence":0.9}',
        '{"reasoning":12,"answer":"Paris","confidence":0.9}',
    ],
)
def test_reasoning_first_rejects_missing_invalid_or_misordered_reasoning(
    client: LLMClient,
    monkeypatch: pytest.MonkeyPatch,
    reply: str,
) -> None:
    monkeypatch.setattr(MockLLMClient, "complete", lambda *_args: (reply, 20, 10))
    result = build_llm_nodes(client)["large"].run(
        {"question": "What is the capital?"}, {}
    )

    assert result.status == "parse_failed" and result.output == ""
    assert result.extra == {"confidence": 0.0, "json_valid": False}
    assert len(result.records) == 2


def test_prompt_only_mode_takes_last_valid_object(
    client: LLMClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def complete(
        _mock: MockLLMClient,
        _key: str,
        _messages: Sequence[ChatCompletionMessageParam],
        max_tokens: int,
        json_mode: bool,
    ) -> tuple[str, int, int]:
        assert not json_mode
        assert max_tokens == client.get_model("small").max_tokens
        text = (
            'Draft: {"answer":"London","confidence":0.3}\n'
            '```json\n{"confidence":0.91,"answer":"Paris {France}"}\n```\n'
            'Metadata: {"finished":true}'
        )
        return text, 24, 12

    monkeypatch.setattr(MockLLMClient, "complete", complete)
    result = build_llm_nodes(client)["small"].run(
        {"question": "What is the capital?"}, {}
    )

    assert result.status == "ok"
    assert result.output == "Paris {France}"
    assert result.extra["confidence"] == 0.91
    assert len(result.records) == 1


def test_repair_counts_both_calls_and_respects_token_override(
    client: LLMClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    ticks = iter((0.0, 0.25, 1.0, 1.5))
    monkeypatch.setattr(llm, "perf_counter", lambda: next(ticks))
    lengths: list[int] = []

    def complete(
        _mock: MockLLMClient,
        _key: str,
        messages: Sequence[ChatCompletionMessageParam],
        max_tokens: int,
        json_mode: bool,
    ) -> tuple[str, int, int]:
        assert json_mode
        assert max_tokens == 2048
        lengths.append(len(messages))
        if len(messages) == 2:
            return 'Outside strict JSON: {"answer":"Paris","confidence":0.7}', 10, 5
        assert "previous output failed JSON validation" in str(messages[-1]["content"])
        assert "reasoning, answer, and confidence in that order" in str(
            messages[-1]["content"]
        )
        return (
            '{"reasoning":"Paris is the capital.","answer":"Paris","confidence":0.9}',
            30,
            8,
        )

    monkeypatch.setattr(MockLLMClient, "complete", complete)
    node = LLMNode(client, "large", "Answer briefly.", max_tokens=2048)
    result = node.run({"question": "What is the capital?"}, {})
    model = client.get_model("large")
    expected_cost = (
        40 * model.price_in_per_1m + 13 * model.price_out_per_1m
    ) / 1_000_000

    assert lengths == [2, 3]
    assert result.status == "ok" and result.output == "Paris"
    assert result.extra["reasoning"] == "Paris is the capital."
    assert [record.status for record in result.records] == ["parse_failed", "ok"]
    assert sum(record.latency_s for record in result.records) == 0.75
    assert sum(record.cost_usd for record in result.records) == pytest.approx(
        expected_cost
    )


def test_node_does_not_repair_api_errors(
    client: LLMClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def complete(*_args: object) -> tuple[str, int, int]:
        raise APIConnectionError(
            request=httpx.Request("POST", "https://provider.invalid")
        )

    monkeypatch.setattr(MockLLMClient, "complete", complete)
    result = build_llm_nodes(client)["small"].run(
        {"question": "What is the capital?"}, {}
    )

    assert result.status == "api_error" and result.output == ""
    assert result.extra["confidence"] == 0.0
    assert [record.status for record in result.records] == ["api_error"]
