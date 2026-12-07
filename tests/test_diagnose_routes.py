from pathlib import Path

from bench._jsonl import encode_row
from bench.diagnose_routes import diagnose_routes


def test_route_report_distinguishes_historical_and_recorded_plan_fields(
    tmp_path: Path,
) -> None:
    old_route = {
        "item_id": "old",
        "system": "neuroroute",
        "difficulty_label": "easy",
        "correct": False,
        "stop_reason": "max_latency_s",
        "nodes": [{"node": "llm"}],
        "escalations": [],
        "prediction": "A",
        "gold_answer": "B",
        "estimator_latency_s": 4.0,
        "total_latency_s": 8.0,
    }
    new_route = {
        **old_route,
        "item_id": "new",
        "correct": True,
        "prediction": "B",
        "estimator_latency_excl_backoff_s": 3.0,
        "estimate": {
            "difficulty": 0.3,
            "risk": "low",
            "needs_retrieval": False,
            "needs_tool": False,
        },
        "configured_budget": {"max_latency_s": 8},
        "plans": [
            {
                "nodes": [{"id": "llm", "type": "llm", "params": {"tier": "small"}}],
                "budget": {"max_latency_s": 10, "budget_excludes_backoff": True},
            }
        ],
    }
    baselines = [
        {
            "item_id": "old",
            "system": "always_small",
            "correct": True,
            "total_cost_usd": 0.01,
        },
        {
            "item_id": "old",
            "system": "fixed_pipeline",
            "correct": True,
            "total_cost_usd": 0.02,
        },
    ]
    source = tmp_path / "log.jsonl"
    source.write_bytes(
        b"".join(encode_row(row) for row in [old_route, new_route, *baselines])
    )
    output = tmp_path / "routes.md"
    diagnose_routes(source, output)
    report = output.read_text(encoding="utf-8")

    errors, easy = report.split("## Easy items")
    assert "| new |" not in errors
    assert (
        "| old | easy | incorrect | — | — | — | — | — | llm | none | max_latency_s | A | B | 4 | 8 | always_small |"
        in errors
    )
    assert (
        "| new | easy | correct | 0.3 | low | False | False | 1. llm (small) |" in easy
    )
    assert "| easy | False | small | 1 |" in report
    assert "| easy | — | — | 1 |" in report
    assert "| old | easy | 4 | — | — | — |" in report
    assert "| new | easy | 4 | 8 | 10 | 30.0% |" in report
