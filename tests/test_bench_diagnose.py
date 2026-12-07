from pathlib import Path
from typing import Any

from bench._jsonl import encode_row
from bench.diagnose import diagnose


def _row(
    system: str,
    item: str,
    *,
    correct: bool,
    cost: float,
    latency: float = 1,
    estimator_cost: float = 0.0,
    estimator_latency: float = 0.0,
    **fields: Any,
) -> dict[str, Any]:
    return {
        "system": system,
        "item_id": item,
        "difficulty_label": "easy" if item == "e" else "hard",
        "correct": correct,
        "prediction": "Example prediction",
        "run_status": "ok",
        "stop_reason": "completed",
        "total_cost_usd": cost,
        "total_latency_s": latency,
        "estimator_cost_usd": estimator_cost,
        "estimator_latency_s": estimator_latency,
        "nodes": [{"node": "llm", "latency_s": latency - estimator_latency}],
        **fields,
    }


def test_diagnostics_use_reported_values_and_keep_missing_telemetry_unknown(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "tiny.jsonl"
    output = tmp_path / "results" / "diagnostics.md"
    log = [
        _row("always_small", "e", correct=True, cost=0.005),
        _row(
            "always_large",
            "e",
            correct=False,
            cost=0.020,
            latency=3,
            retry_count=1,
            finish_reason="length",
            tokens_out=8,
            run_status="parse_failed",
            prediction="Cut | off",
        ),
        _row("fixed_pipeline", "e", correct=True, cost=0.012, latency=2, retry_count=0),
        _row(
            "neuroroute",
            "e",
            correct=False,
            cost=0.014,
            latency=4,
            stop_reason="max_latency_s",
            estimator_cost=0.004,
            estimator_latency=2,
            escalations=[{"rung": "increase_max_tokens"}],
        ),
        _row("always_small", "h", correct=False, cost=0.010, latency=2),
        _row(
            "always_large",
            "h",
            correct=False,
            cost=0.018,
            latency=2,
            nodes=[
                {
                    "node": "llm",
                    "latency_s": 2,
                    "tokens_out": 7,
                    "finish_reason": "stop",
                }
            ],
        ),
        _row("fixed_pipeline", "h", correct=True, cost=0.020, latency=2),
        _row(
            "neuroroute",
            "h",
            correct=True,
            cost=0.020,
            latency=5,
            stop_reason="max_cost",
            estimator_cost=0.004,
            estimator_latency=1,
        ),
        _row("always_small", "u", correct=False, cost=0.010),
        _row("always_large", "u", correct=False, cost=0.019),
        _row("fixed_pipeline", "u", correct=False, cost=0.030),
        _row(
            "neuroroute",
            "u",
            correct=False,
            cost=0.010,
            stop_reason="max_cost",
            estimator_cost=0.002,
            estimator_latency=0.2,
        ),
    ]
    raw.write_bytes(b"".join(encode_row(row) for row in log))
    diagnose(raw, output)
    report = output.read_text(encoding="utf-8")

    assert "| Confirmed max-token truncation | 1 |" in report
    assert "| Confirmed normal finish, wrong answer | 1 |" in report
    assert "| Generation finish unavailable | 1 |" in report
    assert (
        r"| e | easy | parse_failed | completed | length | 8 | yes | Cut \| off |"
        in report
    )
    assert (
        "| h | hard | ok | completed | stop | 7 | no | Example prediction |" in report
    )
    assert (
        "| u | hard | ok | completed | — | — | unknown | Example prediction |" in report
    )

    assert "| overall | max_cost | 2 | 1 | 1 |" in report
    assert "| overall | max_latency_s | 1 | 0 | 1 |" in report
    assert "| hard | max_cost | 2 | 1 | 1 |" in report
    assert "| overall | 1 | 1 | 2 |" in report
    assert "| always_large | easy | 1 | 0.0% | 0.02 | 3 | 1 | 0 |" in report
    assert "| neuroroute | hard | 2 | 50.0% | 0.015 | 3 | 0 | 2 |" in report
    assert "| overall | 3 | 0.01 | 22.7% | 3.2 | 32.0% |" in report
    assert "| easy | 1 | 0.004 | 28.6% | 2 | 50.0% |" in report

    assert "| Oracle | 3 | 2 | 66.7% | 0.00833333 |" in report
    assert "| Fixed pipeline | 3 | 2 | 66.7% | 0.0206667 |" in report
    assert "mean cost on answerable items was 0.0125 USD" in report
    assert "| always_small | 1 |" in report
    assert "| always_large | 0 |" in report
    assert "| fixed_pipeline | 1 |" in report
    assert "| No baseline correct | 1 |" in report

    assert "Provider retry counts are recorded for 2 of 12 rows" in report
    assert "| With retries | 1 | 3 |" in report
    assert "| Without retries | 1 | 2 |" in report
    assert "| Retry count unavailable | 10 |" in report
    assert "latency for 12 of 12 rows" in report
