from pathlib import Path

import pytest
import yaml

from bench._jsonl import encode_row
from bench.run_bench import settings_fingerprint
from bench.select_document_policy import select_policy
from neuroroute.planner import load_settings


@pytest.mark.parametrize(
    ("split", "candidate_correct", "winner"),
    [("train", True, "conditional"), ("train", False, "control"), ("test", True, None)],
)
def test_select_document_policy(tmp_path, split, candidate_correct, winner):
    settings = yaml.safe_load(Path("config/settings.yaml").read_text(encoding="utf-8"))
    settings["estimator"] = "fast"
    dataset = tmp_path / "items.jsonl"
    dataset.write_bytes(
        encode_row({"id": "doc-1", "split": "train", "difficulty_label": "moderate"})
    )
    logs = []
    for arm, enabled in [("control", False), ("conditional", True)]:
        config = tmp_path / f"{arm}.yaml"
        config.write_text(
            yaml.safe_dump({**settings, "conditional_retrieval_review": enabled}),
            encoding="utf-8",
        )
        log = tmp_path / f"{arm}.jsonl"
        log.write_bytes(
            encode_row(
                {
                    "item_id": "doc-1",
                    "system": "neuroroute",
                    "split": split,
                    "difficulty_label": "moderate",
                    "settings_sha256": settings_fingerprint(load_settings(config)),
                    "correct": candidate_correct if enabled else True,
                    "total_cost_usd": 0.001 if enabled else 0.002,
                    "total_latency_s": 1.0,
                    "total_tokens": 123,
                    "run_status": "ok",
                    "calls": [],
                    "estimate": {"fallback_used": False},
                }
            )
        )
        logs.append(log)

    if winner is None:
        with pytest.raises(ValueError, match="train-only"):
            select_policy(*logs, dataset, tmp_path)
    else:
        chosen = select_policy(*logs, dataset, tmp_path)
        assert chosen.read_bytes() == (tmp_path / f"{winner}.yaml").read_bytes()
        assert select_policy(*logs, dataset, tmp_path) == chosen
        chosen.write_text("Frozen configuration\n", encoding="utf-8")
        with pytest.raises(ValueError, match="already frozen"):
            select_policy(*logs, dataset, tmp_path)
