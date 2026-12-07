import csv
import json
import sys
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from bench._jsonl import encode_row
from bench.analyze import _calibration, _routing, analyze, main, read_logs


def _row(
    system: str, item: str, correct: bool, cost: float, **extra: Any
) -> dict[str, Any]:
    return {
        "system": system,
        "item_id": item,
        "correct": correct,
        "total_cost_usd": cost,
        "total_latency_s": 1.0,
        "total_tokens": 100,
        "confidence": 0.95,
        "difficulty_label": "easy",
        "split": "test",
        "run_status": "ok",
        "stop_reason": "completed",
        "escalations": [],
        "estimator_cost_usd": 0.0,
        "timestamp": "2026-12-06T12:00:00+00:00",
        **extra,
    }


def test_analysis_derives_repeatable_outputs_from_raw_logs(tmp_path: Path) -> None:
    rows = [
        _row(
            "neuroroute",
            "cheap",
            True,
            0.003,
            latency_excl_backoff_s=0.5,
            estimator_cost_usd=0.001,
            stop_reason="confidence_threshold",
        ),
        _row(
            "neuroroute",
            "costly",
            True,
            0.009,
            confidence=0.5,
            total_latency_s=3.0,
            latency_excl_backoff_s=1.0,
            estimator_cost_usd=0.002,
            escalations=[{"rung": "upgrade_model", "failure_reason": "low_confidence"}],
        ),
        _row(
            "neuroroute",
            "under",
            False,
            0.004,
            confidence=0.9,
            run_status="api_error",
            stop_reason="api_error",
        ),
        _row(
            "neuroroute",
            "wrong",
            False,
            0.004,
            confidence=0.2,
            run_status="parse_failed",
        ),
        _row("neuroroute", "train", True, 999.0, split="train"),
        _row("fixed_pipeline", "cheap", True, 0.005),
        _row("fixed_pipeline", "costly", True, 0.007),
        _row("always_small", "cheap", True, 0.002),
        _row("always_large", "under", True, 0.01),
        *(
            _row(system, "wrong", False, 0.005)
            for system in ("always_small", "always_large", "fixed_pipeline")
        ),
    ]
    raw = tmp_path / "demo.jsonl"
    raw.write_bytes(b"".join(encode_row(row) for row in rows))
    output = tmp_path / "results"
    analyze([raw], output)
    files = {path.name: path.read_bytes() for path in output.iterdir()}
    analyze([raw], output)
    assert files == {path.name: path.read_bytes() for path in output.iterdir()}
    assert set(files) == {
        "summary.csv",
        "summary.md",
        "cost_vs_accuracy.png",
        "latency_by_difficulty.png",
        "calibration_reliability.png",
        "neuroroute_stop_reasons.png",
    }
    assert all(
        data.startswith(b"\x89PNG\r\n\x1a\n")
        for name, data in files.items()
        if name.endswith(".png")
    )

    metrics = list(csv.DictReader(files["summary.csv"].decode().splitlines()))
    [overall] = [
        row
        for row in metrics
        if row["system"] == "neuroroute" and row["difficulty_label"] == "overall"
    ]
    assert int(overall["count"]) == 4
    assert float(overall["accuracy"]) == 0.5
    assert overall["rescored_accuracy"] == ""
    assert float(overall["average_cost_usd"]) == pytest.approx(0.005)
    assert float(overall["median_cost_usd"]) == 0.004
    assert float(overall["average_latency_s"]) == 1.5
    assert float(overall["p95_latency_s"]) == pytest.approx(2.7)
    assert float(overall["average_latency_excl_backoff_s"]) == 0.75
    assert float(overall["p95_latency_excl_backoff_s"]) == pytest.approx(0.975)
    assert all(
        row["average_latency_excl_backoff_s"] == ""
        for row in metrics
        if row["system"] == "fixed_pipeline"
    )
    assert int(overall["total_tokens"]) == 400
    assert (
        float(overall["parse_failure_rate"]) == float(overall["api_error_rate"]) == 0.25
    )
    assert (
        float(overall["escalation_rate"])
        == float(overall["average_escalations"])
        == 0.25
    )
    assert float(overall["estimator_overhead_share"]) == pytest.approx(0.15)
    assert int(overall["confidently_wrong"]) == 1
    assert json.loads(overall["stop_reason_counts"]) == {
        "api_error": 1,
        "completed": 2,
        "confidence_threshold": 1,
    }

    report = files["summary.md"].decode()
    assert f"| demo | {sha256(raw.read_bytes()).hexdigest()} |" in report
    assert "| 0.5–0.7 | 1 | 0.5 | 1 |" in report
    assert "| Correct and cheaper than fixed pipeline | 1 |" in report
    assert "| Correct and more expensive than fixed pipeline | 1 |" in report
    assert "| Incorrect while at least one baseline was correct | 1 |" in report
    assert "| Incorrect and all baselines were incorrect | 1 |" in report
    assert (
        "| cheap | Correct and cheaper than fixed pipeline | always_small | 0.002 |"
        in report
    )


def test_latest_pair_is_selected_and_calibration_boundaries_do_not_overlap(
    tmp_path: Path,
) -> None:
    old = tmp_path / "old.jsonl"
    new = tmp_path / "new.jsonl"
    old.write_bytes(encode_row(_row("neuroroute", "item", False, 0.003)))
    latest = _row(
        "neuroroute", "item", True, 0.002, timestamp="2026-12-06T13:00:00+00:00"
    )
    new.write_bytes(encode_row(latest) + b'{"torn":')
    rows, sources = read_logs([old, new])
    assert len(sources) == 2 and rows == [latest]
    assert _routing(rows) == [("item", "correct_missing_fixed", None, None)]

    buckets = _calibration(
        [
            _row("neuroroute", str(i), False, 0, confidence=i)
            for i in (0, 0.5, 0.7, 0.9, 1.0, None)
        ]
    )
    assert [bucket[1] for bucket in buckets] == [1, 1, 1, 2]


def test_cli_selects_rescored_log_and_excludes_items_only_in_sensitivity_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = tmp_path / "run.rescored.jsonl"
    rows = [
        _row("neuroroute", "keep", True, 0.001, original_correct=False),
        _row("neuroroute", "bad-label", False, 0.003, difficulty_label="hard"),
        _row("fixed_pipeline", "bad-label", False, 0.010, difficulty_label="hard"),
    ]
    raw.write_bytes(b"".join(encode_row(row) for row in rows))
    original = tmp_path / "main"
    analyze([raw], original)
    output = tmp_path / "with-sensitivity"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "analyze",
            "--log-file",
            str(raw),
            "--output",
            str(output),
            "--exclude-items",
            "bad-label,absent",
            "--exclude-reason",
            "bad-label=Gold arithmetic error",
        ],
    )
    main()

    assert (output / "summary.csv").read_bytes() == (
        original / "summary.csv"
    ).read_bytes()
    report = (output / "summary.md").read_text(encoding="utf-8")
    unchanged, sensitivity = report.split("\n## Sensitivity analysis", 1)
    assert unchanged == (original / "summary.md").read_text(encoding="utf-8")
    assert "| bad-label | 2 | Gold arithmetic error |" in sensitivity
    assert "| absent | 0 | Requested via --exclude-items |" in sensitivity
    assert "| neuroroute | overall | 1 | 0 | 1 | 0.001 |" in sensitivity
    assert "| fixed_pipeline | overall |" not in sensitivity
    main_metrics = list(
        csv.DictReader(
            (output / "summary.csv").read_text(encoding="utf-8").splitlines()
        )
    )
    [overall] = [
        row
        for row in main_metrics
        if row["system"] == "neuroroute" and row["difficulty_label"] == "overall"
    ]
    assert int(overall["count"]) == 2
    assert float(overall["accuracy"]) == 0.0
    assert float(overall["rescored_accuracy"]) == 0.5
    assert int(overall["confidently_wrong"]) == 2
    assert int(overall["rescored_confidently_wrong"]) == 1
    assert "| 0.9–1 | 2 | 0.95 | 0 | 0.5 |" in unchanged
    assert "| Correct with no fixed pipeline run to compare | 0 | 1 |" in unchanged
