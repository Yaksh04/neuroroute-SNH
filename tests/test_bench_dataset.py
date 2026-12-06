from collections import Counter
from pathlib import Path

import pytest

from bench._jsonl import encode_row, read_rows
from bench.build_dataset import build_dataset


def _source(path: Path, prefix: str, count: int, **fields: str) -> None:
    path.write_bytes(
        b"".join(
            encode_row(
                {
                    "id": f"{prefix}-{index}",
                    "question": f"Question {index}?",
                    "source": prefix,
                    **fields,
                }
            )
            for index in range(count)
        )
    )


def test_build_is_reproducible_stratified_and_disjoint(tmp_path: Path) -> None:
    _source(tmp_path / "easy_arc_subset.jsonl", "arc", 10, gold_answer="B")
    _source(tmp_path / "easy_handmade.jsonl", "manual", 5, gold_answer="1.5")
    _source(
        tmp_path / "squad_subset.jsonl",
        "squad",
        10,
        gold_answer="Forty days",
        gold_context_id="ctx-1",
    )
    _source(tmp_path / "gsm8k_subset.jsonl", "gsm", 10, gold_answer="500")
    output = tmp_path / "benchmark.jsonl"
    items = build_dataset(tmp_path, output, seed=89)
    first = output.read_bytes()
    assert items == build_dataset(tmp_path, output, seed=89)
    assert first == output.read_bytes()

    rows = list(read_rows(output))
    train = {row["id"] for row in rows if row["split"] == "train"}
    test = {row["id"] for row in rows if row["split"] == "test"}
    assert train.isdisjoint(test)
    assert len(train | test) == len(rows) == 35
    assert Counter((row["difficulty_label"], row["split"]) for row in rows) == {
        ("easy", "train"): 9,
        ("easy", "test"): 6,
        ("moderate", "train"): 6,
        ("moderate", "test"): 4,
        ("hard", "train"): 6,
        ("hard", "test"): 4,
    }
    assert all(row["answer_type"] == "letter" for row in rows if row["source"] == "arc")
    assert all(
        row["answer_type"] == "numeric"
        for row in rows
        if row["source"] in ("manual", "gsm")
    )
    assert all(
        row["gold_context_id"] == "ctx-1" for row in rows if row["source"] == "squad"
    )
    assert all(
        row["gold_context_id"] is None for row in rows if row["source"] != "squad"
    )


def test_refuses_duplicate_ids_across_source_files(tmp_path: Path) -> None:
    _source(tmp_path / "easy_arc_subset.jsonl", "duplicate", 1, gold_answer="A")
    _source(tmp_path / "squad_subset.jsonl", "duplicate", 1, gold_answer="Paris")
    _source(tmp_path / "gsm8k_subset.jsonl", "gsm", 1, gold_answer="1")
    with pytest.raises(ValueError, match="Duplicate benchmark item ID"):
        build_dataset(tmp_path, tmp_path / "benchmark.jsonl", seed=1)
