import sys
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock

import joblib
import numpy as np
import pytest

from bench import train_estimator
from bench._jsonl import encode_row, read_rows
from bench.audit_labels import audit_labels
from bench.build_dataset import BenchmarkItem
from bench.build_route_labels import RouteLabel, build_route_labels
from neuroroute.planner import load_settings


def _write(path: Path, rows: list[dict]) -> Path:
    path.write_bytes(b"".join(encode_row(row) for row in rows))
    return path


def _item(item_id: str, split: str) -> dict:
    return asdict(
        BenchmarkItem(
            item_id,
            "easy",
            f"Question {item_id}?",
            "A",
            "letter",
            None,
            "arc_easy",
            split,
        )
    )


def _result(
    item: str, system: str, correct: bool, cost: float = 1, split: str = "train"
) -> dict:
    return {
        "item_id": item,
        "system": system,
        "correct": correct,
        "total_cost_usd": cost,
        "split": split,
    }


def test_labels_choose_cheapest_correct_baseline_and_include_large_only_on_request(
    tmp_path: Path,
) -> None:
    dataset = _write(
        tmp_path / "dataset.jsonl", [_item(name, "train") for name in ("a", "b", "c")]
    )
    small = _write(
        tmp_path / "small.jsonl",
        [
            _result("a", "always_small", True, 1),
            _result("b", "always_small", True, 2),
            _result("c", "always_small", False),
        ],
    )
    fixed = _write(
        tmp_path / "fixed.jsonl",
        [
            _result("a", "fixed_pipeline", True, 2),
            _result("b", "fixed_pipeline", True, 1),
            _result("c", "fixed_pipeline", False),
            _result("a", "always_large", True, 0.1),
        ],
    )
    output = tmp_path / "labels.jsonl"

    build_route_labels([small, fixed], dataset, output)
    records = list(read_rows(output))
    assert [row["route"] for row in records] == [
        "direct_small",
        "rag_medium",
        "hard_verify",
    ]
    assert [row["selected_system"] for row in records] == [
        "always_small",
        "fixed_pipeline",
        None,
    ]
    [first, *_] = build_route_labels(
        [small, fixed], dataset, output, include_large=True
    )
    assert first.route == "hard_verify" and first.selected_system == "always_large"

    build_route_labels([small, fixed], dataset, output, merge_verify=True)
    merged = list(read_rows(output))
    assert [row["route"] for row in merged] == [
        "direct_small",
        "needs_retrieval",
        "needs_retrieval",
    ]
    assert [row["selected_system"] for row in merged] == [
        "always_small",
        "fixed_pipeline",
        None,
    ]


@pytest.mark.parametrize("logged_split", ["train", "test"])
def test_route_label_builder_refuses_test_items(
    tmp_path: Path, logged_split: str
) -> None:
    dataset = _write(tmp_path / "dataset.jsonl", [_item("test-item", "test")])
    log = _write(
        tmp_path / "raw.jsonl",
        [_result("test-item", "always_small", True, split=logged_split)],
    )
    output = tmp_path / "labels.jsonl"
    with pytest.raises(ValueError, match="[Tt]rain"):
        build_route_labels([log], dataset, output)
    assert not output.exists()


def test_holdout_flag_trains_cv_and_threshold_without_the_held_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    training = [
        RouteLabel(
            f"small-{i}", f"Small question {i}?", "arc_easy", "train", "direct_small"
        )
        for i in range(5)
    ]
    training += [
        RouteLabel(
            f"rag-{i}", f"Retrieval question {i}?", "squad", "train", "rag_medium"
        )
        for i in range(5)
    ]
    heldout = [
        RouteLabel(f"held-{i}", f"Held question {i}?", "gsm8k", "train", "hard_verify")
        for i in range(2)
    ]
    labels = _write(
        tmp_path / "labels.jsonl", [asdict(row) for row in [*training, *heldout]]
    )
    settings = tmp_path / "settings.yaml"
    settings.write_text(
        Path("config/settings.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    output = tmp_path / "estimator.joblib"
    embedder = Mock()
    embedder.embed_queries.side_effect = lambda questions: np.asarray(
        [[float(query.startswith("Small"))] for query in questions], dtype=np.float32
    )
    monkeypatch.setattr(train_estimator.Retriever, "load", Mock(return_value=embedder))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_estimator",
            "--labels",
            str(labels),
            "--settings",
            str(settings),
            "--output",
            str(output),
            "--holdout-source",
            "gsm8k",
        ],
    )

    train_estimator.main()

    assert [call.args[0] for call in embedder.embed_queries.call_args_list] == [
        [row.question for row in training],
        [row.question for row in heldout],
    ]
    assert set(joblib.load(output).classes_) == {"direct_small", "rag_medium"}
    assert load_settings(settings).fallback_threshold == 0.0
    cv, held = capsys.readouterr().out.split("Held-out gsm8k accuracy")
    assert "Five-fold CV accuracy: 100.0%" in cv
    assert "| gsm8k |" not in cv and "| gsm8k | 2 | 0.0% |" in held


def test_holdout_report_includes_all_sources_and_retrieval_metrics(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sources = ["arc_easy", "squad", "gsm8k"]
    labels = []
    for source in sources:
        for index in range(3):
            labels.extend(
                [
                    RouteLabel(
                        f"{source}-small-{index}",
                        f"Small question {index}?",
                        source,
                        "train",
                        "direct_small",
                    ),
                    RouteLabel(
                        f"{source}-retrieve-{index}",
                        f"Retrieve this longer question {index}?",
                        source,
                        "train",
                        "needs_retrieval",
                    ),
                ]
            )
    embedder = Mock()
    embedder.embed_queries.side_effect = lambda questions: np.asarray(
        [[float(query.startswith("Small"))] for query in questions], dtype=np.float32
    )
    output = tmp_path / "estimator_report.md"
    train_estimator.write_holdout_report(
        labels, embedder, 42, sources, Path("labels.jsonl"), output
    )

    report = output.read_text(encoding="utf-8")
    for source in sources:
        assert f"## Hold out {source}" in report
        assert f"Held-out {source} accuracy: 100.0%" in report
    assert report.count("Majority-class baseline accuracy 41.7%") == 3
    assert report.count("Majority-class baseline accuracy 50.0%") == 3
    assert (
        "| Binary retrieval accuracy | Retrieval precision | Retrieval recall |"
        in report
    )
    assert "| 100.0% | 100.0% | 100.0% |" in report
    assert "| Source | Items | Accuracy | Prompted fallback rate |" in report
    assert "| squad | 6 | 100.0% | 0.0% |" in report
    assert "| Actual / predicted | direct_small | needs_retrieval |" in report
    assert "Wrote" in capsys.readouterr().out


def test_cross_validation_scores_single_class_fold_without_label_leakage() -> None:
    labels = np.asarray(["direct_small"] * 9 + ["needs_retrieval"])
    features = np.arange(10, dtype=np.float32).reshape(-1, 1)

    predictions = train_estimator._cross_validate(features, labels, seed=42)

    assert predictions.majority_only_folds == 1
    assert predictions.routes[-1] == predictions.majority[-1] == "direct_small"
    assert predictions.confidence[-1] == 0.0


def test_audit_prints_hard_labels_with_budget_and_parse_flags(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    labels = _write(
        tmp_path / "labels.jsonl",
        [
            asdict(
                RouteLabel(
                    "hard", "A long question " * 20, "gsm8k", "train", "hard_verify"
                )
            ),
            asdict(
                RouteLabel(
                    "easy-a", "Easy question A", "arc_easy", "train", "direct_small"
                )
            ),
            asdict(
                RouteLabel(
                    "easy-b", "Easy question B", "arc_easy", "train", "direct_small"
                )
            ),
        ],
    )
    outcomes = _write(
        tmp_path / "train.jsonl",
        [
            {
                **_result("hard", "always_small", False),
                "prediction": "12",
                "gold_answer": "15",
                "scoring_method": "numeric",
                "run_status": "ok",
                "stop_reason": "max_latency_s",
            },
            {
                **_result("hard", "fixed_pipeline", False),
                "prediction": "",
                "gold_answer": "15",
                "scoring_method": "parse_failed",
                "run_status": "parse_failed",
                "stop_reason": "completed",
            },
        ],
    )
    output = tmp_path / "audit.md"
    audit_labels(labels, outcomes, output)

    report = output.read_text(encoding="utf-8")
    assert "Majority-class baseline accuracy (direct_small) 66.7% (2/3)" in report
    assert "| hard | gsm8k | A long question" in report
    assert (
        "… | 15 | 12 | numeric | ok | max_latency_s |  | parse_failed | parse_failed | completed | always_small | fixed_pipeline |"
        in report
    )
    assert "easy-a" not in report
    assert capsys.readouterr().out == report
