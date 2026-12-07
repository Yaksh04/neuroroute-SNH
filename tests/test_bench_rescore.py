from pathlib import Path

import pytest

from bench._jsonl import encode_row, read_rows
from bench.rescore import rescore


def test_rescoring_preserves_original_log_and_reports_changed_ids(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "sample.jsonl"
    arc = {
        "item_id": "arc-digit",
        "system": "always_large",
        "gold_answer": "1",
        "prediction": "A",
        "scoring_method": "letter",
        "correct": False,
        "run_status": "ok",
        "total_latency_s": 4,
    }
    rows = [
        arc,
        {**arc, "system": "always_small", "prediction": "B"},
        {
            **arc,
            "item_id": "gsm-number",
            "gold_answer": "3",
            "prediction": "Total: 3.",
            "scoring_method": "numeric",
            "correct": True,
        },
        {
            **arc,
            "item_id": "failed",
            "system": "always_small",
            "run_status": "parse_failed",
            "scoring_method": "parse_failed",
        },
    ]
    before = b"".join(encode_row(row) for row in rows)
    source.write_bytes(before)

    output = rescore(source, tmp_path)
    assert output == tmp_path / "sample.rescored.jsonl"
    results = list(read_rows(output))
    assert [row["original_correct"] for row in results] == [False, False, True, False]
    assert [row["correct"] for row in results] == [True, False, True, False]
    assert [row["scoring_method"] for row in results] == [
        "letter",
        "letter",
        "numeric",
        "parse_failed",
    ]
    assert [row["prediction"] for row in results] == [row["prediction"] for row in rows]
    assert all(row["total_latency_s"] == 4 for row in results)
    logs = capsys.readouterr().out
    assert "always_large: 1 correctness changes (arc-digit)" in logs
    assert "always_small: 0 correctness changes" in logs

    sidecar = output.read_bytes()
    with pytest.raises(FileExistsError):
        rescore(source, tmp_path)
    assert output.read_bytes() == sidecar
    assert source.read_bytes() == before
