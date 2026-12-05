import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from openai.types.chat import ChatCompletionMessageParam

from neuroroute.cache import DiskCache
from neuroroute.config import load_config
from neuroroute.llm import LLMClient, MockLLMClient
from neuroroute.nodes.verifier_node import VerifierNode

_INPUTS: dict[str, object] = {
    "question": "What is the capital of France?",
    "candidate_answer": "Paris.",
}


@pytest.fixture
def verifier(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> VerifierNode:
    monkeypatch.setenv("NEUROROUTE_MOCK", "1")
    registry = load_config(env_path=tmp_path / ".env")
    client = LLMClient(registry, DiskCache(tmp_path / "responses.sqlite3"))
    return VerifierNode(client, "medium")


@pytest.mark.parametrize("verdict", ["supports", "contradicts", "unsure"])
def test_verifier_requests_strict_json_and_preserves_verdict(
    verifier: VerifierNode, monkeypatch: pytest.MonkeyPatch, verdict: str
) -> None:
    def complete(
        _mock: MockLLMClient,
        _key: str,
        messages: Sequence[ChatCompletionMessageParam],
        max_tokens: int,
        json_mode: bool,
    ) -> tuple[str, int, int]:
        assert json_mode
        assert max_tokens == verifier.client.get_model(verifier.tier).max_tokens
        system, user = messages
        assert system["role"] == "system" and '"verdict"' in str(system["content"])
        assert user["role"] == "user"
        assert user["content"] == (
            "Question:\nWhat is the capital of France?\n\n"
            'Context passages:\nParis is in France.\n\nCandidate answer:\n"Paris."'
        )
        return json.dumps({"verdict": verdict, "confidence": 0.75}), 20, 7

    monkeypatch.setattr(MockLLMClient, "complete", complete)
    result = verifier.run(_INPUTS, {"passages": ["Paris is in France."]})

    assert result.status == "ok"
    assert result.output == verdict
    assert result.extra == {"verdict": verdict, "confidence": 0.75, "json_valid": True}
    assert result.records[0].node == "verifier"
    assert result.records[0].tokens_out == 7


@pytest.mark.parametrize(
    "text",
    [
        '```json\n{"verdict":"supports","confidence":0.8}\n```',
        '{"verdict":"yes","confidence":0.8}',
        '{"verdict":"supports","confidence":1.1}',
        '{"verdict":"supports","confidence":true}',
        '{"verdict":"supports","verdict":"contradicts","confidence":0.8}',
        '{"verdict":"supports","confidence":0.8,"answer":"Paris"}',
    ],
)
def test_verifier_marks_invalid_json_as_unsure(
    verifier: VerifierNode, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    monkeypatch.setattr(MockLLMClient, "complete", lambda *_args: (text, 20, 7))
    result = verifier.run(_INPUTS, {})

    assert result.status == "parse_failed"
    assert result.output == "unsure"
    assert result.extra["confidence"] == 0.0
    assert result.records[0].raw_failure_text == text


def test_verifier_default_mock_works_without_passages(verifier: VerifierNode) -> None:
    result = verifier.run(_INPUTS, {})

    assert result.status == "ok"
    assert result.output == "unsure"
    assert result.extra["confidence"] == 0.5
