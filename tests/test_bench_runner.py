import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from openai import BadRequestError, RateLimitError

from bench import run_bench
from bench._jsonl import encode_row, read_rows
from bench.build_dataset import BenchmarkItem
from neuroroute import executor, llm
from neuroroute.cache import DiskCache
from neuroroute.config import load_config
from neuroroute.llm import LLMClient, MockLLMClient
from neuroroute.orchestrator import Orchestrator
from neuroroute.planner import load_settings


@pytest.fixture
def runtimes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Orchestrator]:
    monkeypatch.setenv("NEUROROUTE_MOCK", "1")
    registry = load_config(env_path=tmp_path / ".env")
    settings = load_settings()
    retriever = Mock()
    retriever.retrieve.return_value = [("The passage says Paris.", 0.9, "doc-1")]
    base = Orchestrator(
        LLMClient(registry, DiskCache(tmp_path / "base.sqlite3")),
        settings,
        retriever=retriever,
    )
    return {
        system: replace(
            base, client=LLMClient(registry, DiskCache(tmp_path / f"{system}.sqlite3"))
        )
        for system in run_bench.SYSTEMS
    }


def _items() -> list[BenchmarkItem]:
    return (
        [
            BenchmarkItem(
                f"easy-{i}",
                "easy",
                f"Pick option B for exercise {i}.",
                "B",
                "letter",
                None,
                "arc",
                "test",
            )
            for i in range(2)
        ]
        + [
            BenchmarkItem(
                f"moderate-{i}",
                "moderate",
                f"Which city is referenced by passage {i}?",
                "Paris",
                "text",
                "doc-1",
                "squad",
                "test",
            )
            for i in range(2)
        ]
        + [
            BenchmarkItem(
                f"hard-{i}",
                "hard",
                f"What is the total for exercise {i}?",
                "42",
                "numeric",
                None,
                "gsm",
                "test",
            )
            for i in range(2)
        ]
    )


def test_cli_mock_end_to_end_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runtimes: dict[str, Orchestrator]
) -> None:
    dataset = tmp_path / "benchmark.jsonl"
    dataset.write_bytes(b"".join(encode_row(asdict(item)) for item in _items()))
    raw = tmp_path / "raw"
    arguments = [
        "run_bench",
        "--dataset",
        str(dataset),
        "--raw-dir",
        str(raw),
        "--run-id",
        "smoke",
        "--limit",
        "6",
    ]
    monkeypatch.setattr(sys, "argv", arguments)
    monkeypatch.setattr(run_bench, "_make_runtimes", lambda *_args: (runtimes, None))
    run_bench.main()
    path = raw / "smoke.jsonl"
    initial = path.read_bytes()
    rows = list(read_rows(path))

    assert len(rows) == 24
    assert {(row["system"], row["item_id"]) for row in rows} == {
        (system, item.id) for item in _items() for system in run_bench.SYSTEMS
    }
    for row in rows:
        assert row["split"] == "test" and row["run_status"] == "ok"
        assert isinstance(row["correct"], bool) and 0 <= row["confidence"] <= 1
        assert row["prediction"] and row["scoring_method"] and row["timestamp"]
        assert row["total_tokens"] > 0
        assert row["judge"] is None
        assert row["latency_excl_backoff_s"] == pytest.approx(row["total_latency_s"])
        assert row["retry_count"] == 0
        call = row["calls"][0]
        assert call["prompt_tokens"] == call["tokens_in"]
        assert call["completion_tokens"] == call["tokens_out"]
        assert call["finish_reason"] == "stop"
        assert call["request_seconds"] >= 0
        assert row["total_cost_usd"] == pytest.approx(
            row["estimator_cost_usd"] + sum(node["cost_usd"] for node in row["nodes"])
        )
        assert row["total_latency_s"] == pytest.approx(
            row["estimator_latency_s"] + sum(node["latency_s"] for node in row["nodes"])
        )
        if row["system"] == "neuroroute":
            assert row["estimator_latency_s"] > 0
            assert row["escalations"][0]["failure_reason"] == "low_confidence"
            assert row["estimate"]["needs_retrieval"] is False
            assert row["configured_budget"]["max_latency_s"] > 0
            assert len(row["plans"]) == 2
        elif row["system"] == "fixed_pipeline":
            assert row["nodes"][0]["node"] == "retriever"
        else:
            assert not row["cached"]

    # An interrupted write leaves a torn final record. Resuming preserves all complete bytes.
    with path.open("ab") as stream:
        stream.write(b'{"system":"always_large","item_id":')
    call = Mock(side_effect=AssertionError("all pairs are complete"))
    monkeypatch.setattr(MockLLMClient, "complete", call)
    run_bench.main()
    assert path.read_bytes() == initial
    call.assert_not_called()


def test_token_cap_and_failed_provider_calls_are_logged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    runtimes: dict[str, Orchestrator],
) -> None:
    path = tmp_path / "capped.jsonl"
    system = "always_small"
    items = _items()[:2]
    run_bench.run_benchmark(items, [system], path, runtimes, max_daily_tokens=1)
    assert len(list(read_rows(path))) == 1
    assert "--run-id capped" in capsys.readouterr().out
    run_bench.run_benchmark(items, [system], path, runtimes, max_daily_tokens=1)
    assert len(list(read_rows(path))) == 1

    response = httpx.Response(
        429, request=httpx.Request("POST", "https://provider.invalid")
    )
    monkeypatch.setattr(
        MockLLMClient,
        "complete",
        Mock(
            side_effect=RateLimitError("simulated limit", response=response, body=None)
        ),
    )
    run_bench.run_benchmark(items, [system], path, runtimes, max_daily_tokens=100_000)
    saved = list(read_rows(path))
    assert len(saved) == 2 and saved[-1]["run_status"] == "api_error"
    assert saved[-1]["scoring_method"] == "api_error" and not saved[-1]["correct"]


def test_provider_parse_failure_counts_as_incorrect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runtimes: dict[str, Orchestrator]
) -> None:
    details = {
        "code": "json_validate_failed",
        "failed_generation": json.dumps({"answer": "B"}),
    }
    response = httpx.Response(
        400,
        json={"error": details},
        request=httpx.Request("POST", "https://provider.invalid"),
    )
    monkeypatch.setattr(
        MockLLMClient,
        "complete",
        Mock(
            side_effect=BadRequestError("invalid JSON", response=response, body=details)
        ),
    )
    path = tmp_path / "failed.jsonl"
    run_bench.run_benchmark(_items()[:1], ["always_small"], path, runtimes)
    [row] = read_rows(path)
    assert row["run_status"] == row["scoring_method"] == "parse_failed"
    assert not row["correct"]


def test_pacing_sleep_is_outside_all_latency_measurements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runtimes: dict[str, Orchestrator]
) -> None:
    clock = 0.0
    waits = []

    def pause(seconds: float) -> None:
        nonlocal clock
        waits.append(seconds)
        clock += seconds

    def complete(*_args: object) -> tuple[str, int, int]:
        nonlocal clock
        clock += 0.25
        return '{"answer":"B","confidence":0.9}', 100, 5

    monkeypatch.setattr(run_bench, "sleep", pause)
    monkeypatch.setattr(executor, "perf_counter", lambda: clock)
    monkeypatch.setattr(llm, "perf_counter", lambda: clock)
    monkeypatch.setattr(MockLLMClient, "complete", complete)
    path = tmp_path / "paced.jsonl"
    run_bench.run_benchmark(
        _items()[:2], ["always_small"], path, runtimes, sleep_between=120.0
    )

    assert waits == [120.0] and clock == 120.5
    for row in read_rows(path):
        assert row["stop_reason"] == "completed"
        assert row["estimator_latency_s"] == 0.0
        assert row["total_latency_s"] == row["latency_excl_backoff_s"] == 0.25
        [node] = row["nodes"]
        assert node["latency_s"] == node["latency_excl_backoff_s"] == 0.25
        [call] = row["calls"]
        assert call["latency_s"] == call["request_seconds"] == 0.25
