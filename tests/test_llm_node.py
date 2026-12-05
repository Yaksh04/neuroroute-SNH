from collections.abc import Sequence
from pathlib import Path

import pytest
from openai.types.chat import ChatCompletionMessageParam

from neuroroute.cache import DiskCache
from neuroroute.config import ModelRegistry, load_config
from neuroroute.llm import LLMClient, MockLLMClient
from neuroroute.nodes.llm_node import LLMNode, build_llm_nodes


@pytest.fixture
def registry(tmp_path: Path) -> ModelRegistry:
    return load_config(env_path=tmp_path / ".env")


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
        assert result.extra == {"confidence": 0.75, "json_valid": True}
        assert len(result.records) == 1
        assert result.records[0].model == registry.get_model(tier).model_name


def test_node_supplies_system_prompt_and_context_in_json_mode(
    client: LLMClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def complete(
        _mock: MockLLMClient,
        _key: str,
        messages: Sequence[ChatCompletionMessageParam],
        _max_tokens: int,
        json_mode: bool,
    ) -> tuple[str, int, int]:
        assert json_mode
        system, user = messages
        assert system["role"] == "system"
        assert isinstance(system["content"], str)
        assert system["content"].startswith("Answer from the evidence.")
        assert '"confidence"' in system["content"]
        assert user["role"] == "user"
        assert user["content"] == (
            "Question:\nWhat is the capital of France?\n\nContext passages:\n"
            "Paris is the capital of France.\n\nParis is on the Seine."
        )
        return '{"answer":"Paris.","confidence":0.9}', 25, 12

    monkeypatch.setattr(MockLLMClient, "complete", complete)
    node = LLMNode(client, "small", "Answer from the evidence.")
    result = node.run(
        {"question": "What is the capital of France?"},
        {"passages": ["Paris is the capital of France.", "Paris is on the Seine."]},
    )

    assert result.output == "Paris."
    assert result.extra == {"confidence": 0.9, "json_valid": True}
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
def test_invalid_json_falls_back_and_preserves_call_record(
    client: LLMClient, monkeypatch: pytest.MonkeyPatch, reply: str
) -> None:
    monkeypatch.setattr(MockLLMClient, "complete", lambda *_args: (reply, 12, 7))
    result = build_llm_nodes(client)["small"].run(
        {"question": "What is the capital?"}, {}
    )

    assert result.output == reply.strip()
    assert result.extra == {"confidence": 0.0, "json_valid": False}
    assert len(result.records) == 1
    assert result.records[0].tokens_out == 7
