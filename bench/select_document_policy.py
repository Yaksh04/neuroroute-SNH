import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from statistics import mean
from typing import Any

from neuroroute.planner import load_settings

from ._jsonl import read_rows
from .analyze import _table
from .build_dataset import DATASET
from .run_bench import settings_fingerprint


def _document_rows(
    path: Path, train_items: set[str], fingerprint: str
) -> dict[str, dict[str, Any]]:
    rows = list(read_rows(path))
    if any(
        row["split"] != "train"
        or row["difficulty_label"] != "moderate"
        or row["system"] != "neuroroute"
        or row.get("settings_sha256") != fingerprint
        for row in rows
    ):
        raise ValueError(f"Expected train-only NeuroRoute document rows for {path}")
    by_item = {row["item_id"]: row for row in rows}
    if set(by_item) != train_items or len(rows) != len(by_item):
        raise ValueError(f"Expected one row per training document item in {path}")
    return by_item


def _call_stats(rows: list[dict[str, Any]], prefix: str) -> tuple[int, float]:
    calls = [
        call
        for row in rows
        for call in row["calls"]
        if call["node"].startswith(prefix) and not call["cached"]
    ]
    return len(calls), sum(call["cost_usd"] for call in calls)


def select_policy(
    control_log: Path, candidate_log: Path, dataset: Path, output: Path
) -> Path:
    train_items = {
        row["id"]
        for row in read_rows(dataset)
        if row["split"] == "train" and row["difficulty_label"] == "moderate"
    }
    if not train_items:
        raise ValueError("No training document items in dataset")
    configs = {arm: output / f"{arm}.yaml" for arm in ("control", "conditional")}
    control, candidate = (load_settings(path) for path in configs.values())
    if (
        control.estimator != "fast"
        or control.conditional_retrieval_review
        or (replace(control, conditional_retrieval_review=True) != candidate)
    ):
        raise ValueError(
            "Policies must use the fast estimator and differ only in conditional review"
        )
    logs = {"control": control_log, "conditional": candidate_log}
    by_arm = {
        arm: _document_rows(log, train_items, settings_fingerprint(settings))
        for (arm, log), settings in zip(logs.items(), (control, candidate), strict=True)
    }
    metrics = []
    review_costs = []
    outcomes = {}
    for arm, indexed in by_arm.items():
        rows = list(indexed.values())
        correct = sum(row["correct"] for row in rows)
        cost = mean(row["total_cost_usd"] for row in rows)
        outcomes[arm] = (correct, cost)
        metrics.append(
            (
                arm,
                f"{correct}/{len(rows)}",
                f"{cost:.8f}",
                f"{mean(row['total_latency_s'] for row in rows):.3f}",
                sum(row["total_tokens"] for row in rows),
                sum(
                    bool((row.get("estimate") or {}).get("fallback_used"))
                    for row in rows
                ),
                sum(row["run_status"] == "api_error" for row in rows),
            )
        )
        for node in ("estimator", "llm", "sample_", "verifier"):
            count, spend = _call_stats(rows, node)
            review_costs.append((arm, node, count, f"{spend:.8f}"))

    control_correct, control_cost = outcomes["control"]
    candidate_correct, candidate_cost = outcomes["conditional"]
    winner = (
        "conditional"
        if candidate_correct >= control_correct and candidate_cost < control_cost
        else "control"
    )
    gained = sorted(
        item
        for item in train_items
        if by_arm["conditional"][item]["correct"]
        and not by_arm["control"][item]["correct"]
    )
    lost = sorted(
        item
        for item in train_items
        if by_arm["control"][item]["correct"]
        and not by_arm["conditional"][item]["correct"]
    )
    selected = output / "selected.yaml"
    report = [
        "# Document routing study",
        "Both policies ran on the same training document items. The conditional policy advances if it matches or improves accuracy and lowers mean cost.",
        _table(
            (
                "Policy",
                "Correct",
                "Mean USD",
                "Mean seconds",
                "Tokens",
                "Fallbacks",
                "API errors",
            ),
            metrics,
        ),
        _table(("Policy", "Node", "Uncached records", "Total USD"), review_costs),
        _table(
            ("Paired outcome", "Item IDs"),
            (
                ("Correct only with conditional review", ", ".join(gained) or "None"),
                ("Correct only with control", ", ".join(lost) or "None"),
            ),
        ),
        "Independent model calls can produce different answers across policies.",
        f"Selected policy **{winner}**. The frozen configuration is `selected.yaml`.",
        _table(
            ("Run ID", "SHA-256"),
            ((log.stem, sha256(log.read_bytes()).hexdigest()) for log in logs.values()),
        ),
    ]
    generated = {
        selected: configs[winner].read_bytes(),
        output / "training.md": ("\n\n".join(report) + "\n").encode("utf-8"),
    }
    for path, payload in generated.items():
        if path.exists() and path.read_text(encoding="utf-8") != payload.decode(
            "utf-8"
        ).replace("\r\n", "\n"):
            raise ValueError(f"{path} is already frozen. Use a new output directory")
    for path, payload in generated.items():
        if not path.exists():
            path.write_bytes(payload)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare train-only document routing policies"
    )
    parser.add_argument("control_log", type=Path)
    parser.add_argument("candidate_log", type=Path)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        selected = select_policy(
            args.control_log, args.candidate_log, args.dataset, args.output
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote {selected} and training.md")


if __name__ == "__main__":
    main()
