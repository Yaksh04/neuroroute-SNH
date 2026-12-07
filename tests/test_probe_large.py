from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from bench._jsonl import read_rows
from bench.build_dataset import BenchmarkItem
from bench.probe_large import run_probe
from neuroroute.cache import DiskCache
from neuroroute.config import load_config
from neuroroute.llm import LLMClient, MockLLMClient

_ITEM = BenchmarkItem(
    "gsm8k-fixture",
    "hard",
    "What is 6 times 7?",
    "42",
    "numeric",
    None,
    "gsm8k",
    "train",
)


def test_probe_refuses_mixed_splits_before_calling_or_writing(tmp_path: Path) -> None:
    client = Mock(spec=LLMClient)
    output = tmp_path / "probe.jsonl"
    output.write_bytes(b"keep existing results")
    with pytest.raises(ValueError, match="train items only"):
        run_probe(
            client, [_ITEM, replace(_ITEM, id="test-fixture", split="test")], output
        )
    assert output.read_bytes() == b"keep existing results"
    client.generate.assert_not_called()


def test_probe_sends_three_uncached_calls_with_the_same_token_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEUROROUTE_MOCK", "1")
    cache = DiskCache(tmp_path / "responses.sqlite3")
    cache_get, cache_put = Mock(), Mock()
    monkeypatch.setattr(cache, "get", cache_get)
    monkeypatch.setattr(cache, "put", cache_put)
    client = LLMClient(load_config(env_path=tmp_path / ".env"), cache)
    complete = Mock(
        side_effect=[
            ('{"answer":"42","confidence":0.9}', 20, 10),
            (
                '{"reasoning":"Six sets of seven total 42.","answer":"42","confidence":0.9}',
                23,
                17,
            ),
            ('{"answer":"43","confidence":0.9}', 20, 10),
        ]
    )
    monkeypatch.setattr(MockLLMClient, "complete", complete)
    output = tmp_path / "probe.jsonl"
    run_probe(client, [_ITEM], output, max_tokens=123)

    rows = list(read_rows(output))
    assert [(row["tier"], row["schema"], row["correct"]) for row in rows] == [
        ("large", "current", True),
        ("large", "reasoning_first", True),
        ("small", "current", False),
    ]
    assert [row["completion_tokens"] for row in rows] == [10, 17, 10]
    assert all(
        row["split"] == "train" and row["finish_reason"] == "stop" for row in rows
    )
    assert all(row["max_tokens"] == 123 and row["latency_s"] >= 0 for row in rows)
    assert all(call.args[2] == 123 for call in complete.call_args_list)
    assert (
        '"reasoning", "answer", and "confidence" keys, in that order'
        in complete.call_args_list[1].args[1][0]["content"]
    )
    assert '"reasoning"' not in complete.call_args_list[0].args[1][0]["content"]
    cache_get.assert_not_called()
    cache_put.assert_not_called()
