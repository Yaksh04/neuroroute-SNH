import argparse
from collections import Counter
from pathlib import Path
from textwrap import shorten
from typing import Any

from ._jsonl import read_rows
from .analyze import _table
from .build_route_labels import ROUTE_LABELS

TRAIN_LOG = Path("results/raw/train-labels.jsonl")
REPORT = Path("results/label_audit.md")
_SYSTEMS = ("always_small", "fixed_pipeline")
_BUDGET_STOPS = {"max_latency_s", "max_cost"}


def audit_labels(
    labels_path: Path = ROUTE_LABELS, raw_log: Path = TRAIN_LOG, output: Path = REPORT
) -> None:
    labels = list(read_rows(labels_path))
    if not labels:
        raise ValueError("No route labels to audit")
    results = {
        (row["item_id"], row["system"]): row
        for row in read_rows(raw_log)
        if row["split"] == "train" and row["system"] in _SYSTEMS
    }
    counts = Counter(row["route"] for row in labels)
    majority, count = min(counts.items(), key=lambda pair: (-pair[1], pair[0]))
    report = (
        "\n\n".join(
            (
                "# Route label audit",
                f"Labels from `{labels_path.as_posix()}`. Baseline outcomes from `{raw_log.as_posix()}`.",
                _table(("Route", "Items"), sorted(counts.items())),
                f"Majority-class baseline accuracy ({majority}) {count / len(labels):.1%} ({count}/{len(labels)}).",
                "## Hard verify items",
                _table(
                    (
                        "Item ID",
                        "Source",
                        "Question preview",
                        "Gold",
                        "Always-small prediction",
                        "Scoring method",
                        "Run status",
                        "Stop reason",
                        "Fixed-pipeline prediction",
                        "Scoring method",
                        "Run status",
                        "Stop reason",
                        "Latency or cost budget stop",
                        "Parse failure",
                    ),
                    (
                        _audit_row(row, results)
                        for row in labels
                        if row["route"] == "hard_verify"
                    ),
                ),
            )
        )
        + "\n"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8", newline="\n")
    print(report, end="")


def _audit_row(
    label: dict[str, Any], results: dict[tuple[str, str], dict[str, Any]]
) -> tuple[object, ...]:
    item_id = label["item_id"]
    small, fixed = (results.get((item_id, system)) for system in _SYSTEMS)
    if small is None or fixed is None:
        raise ValueError(f"Missing baseline result for {item_id!r}")
    if small["gold_answer"] != fixed["gold_answer"]:
        raise ValueError(f"Baseline gold answers disagree for {item_id!r}")
    budget = [
        row["system"] for row in (small, fixed) if row["stop_reason"] in _BUDGET_STOPS
    ]
    failures = [
        row["system"] for row in (small, fixed) if row["run_status"] == "parse_failed"
    ]
    return (
        item_id,
        label["source"],
        shorten(label["question"], width=120, placeholder="…"),
        small["gold_answer"],
        *(
            row[key]
            for row in (small, fixed)
            for key in ("prediction", "scoring_method", "run_status", "stop_reason")
        ),
        ", ".join(budget) or "none",
        ", ".join(failures) or "none",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit hard_verify labels against their train-run results."
    )
    parser.add_argument("--labels", type=Path, default=ROUTE_LABELS)
    parser.add_argument("--log-file", type=Path, default=TRAIN_LOG)
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    audit_labels(args.labels, args.log_file, args.output)


if __name__ == "__main__":
    main()
