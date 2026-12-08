"""Render README evidence from saved artifacts without running inference."""

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
V1_ID = "live-test-2026-12-06.rescored"
V2_ID = "document-routing-full-2026-12-08"
V2_REPORT = RESULTS / "document-routing-2026-12-08"
SYSTEMS = {
    "always_small": "Always small",
    "always_large": "Always large",
    "fixed_pipeline": "Fixed pipeline",
    "neuroroute": "NeuroRoute",
}
SENSITIVITY_ITEM = "gsm8k-1309"


def _table(headings: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    return "\n".join(
        "| " + " | ".join(row) + " |"
        for row in [headings, ("---",) * len(headings), *rows]
    )


def _overall(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = {
            row["system"]: row
            for row in csv.DictReader(source)
            if row["difficulty_label"] == "overall"
        }
    if rows.keys() != SYSTEMS.keys():
        raise ValueError(f"Expected all four systems in {path}")
    return rows


def _metrics(row: dict[str, str], field: str) -> tuple[str, ...]:
    count = int(row["count"])
    accuracy = float(row[field])
    return (
        f"{accuracy:.1%} ({round(accuracy * count)}/{count})",
        f"${float(row['average_cost_usd']):.6f}",
        f"{float(row['p95_latency_s']):.3f} s",
        f"{int(row['total_tokens']):,}",
    )


def _read_log(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def _findings(v1: list[dict[str, Any]]) -> str:
    wrong = [row for row in v1 if row["system"] == "neuroroute" and not row["correct"]]
    stalls = sum(
        row["stop_reason"] == "max_latency_s"
        and not row["nodes"]
        and row["estimator_latency_s"] > 0
        for row in wrong
    )
    fixes = [row for row in v1 if row["correct"] != row["original_correct"]]
    probe = _read_log(RESULTS / "probe_large.jsonl")

    def score(tier: str, schema: str) -> str:
        rows = [row for row in probe if row["tier"] == tier and row["schema"] == schema]
        return f"{sum(row['correct'] for row in rows)}/{len(rows)}"

    return "\n".join(
        (
            f"- **Estimator-call stalls dominated v1 failures.** In {stalls}/{len(wrong)} incorrect NeuroRoute runs, the estimator consumed the latency budget before any execution node ran. The v1 telemetry could not separate provider request time from backoff. [V1 diagnostics](results/diagnostics.md)",
            f"- **ARC digit labels skewed scoring.** The corrected scorer maps digits `1` through `4` to `A` through `D`. Rescoring changed {len(fixes)} system-item verdicts on {len({row['item_id'] for row in fixes})} item. [Rescored v1 log](results/raw/{V1_ID}.jsonl)",
            f"- **Large-tier output order mattered.** On the same training questions, large scored {score('large', 'current')} with answer-first output and {score('large', 'reasoning_first')} with reasoning-first output. Small scored {score('small', 'current')} with its current schema. The large tier serves as a baseline and can verify answers. The escalation ladder caps answer generation at medium because large still trailed small in this probe. [Schema probe](results/probe_large.jsonl) · [Frozen settings](results/document-routing-2026-12-08/selected.yaml)",
            "- **Budget checks separate retry sleep from execution time.** With `budget_excludes_backoff` enabled, the executor uses measured latency excluding recorded backoff when enforcing the cap. Wall-clock latency is still logged for user-facing comparisons. [Executor](src/neuroroute/executor.py)",
        )
    )


def _holdout_table() -> str:
    report = (RESULTS / "estimator_report.md").read_text(encoding="utf-8")
    rows = []
    for source, section in re.findall(
        r"^## Hold out (\w+)\n(.*?)(?=^## |\Z)", report, re.MULTILINE | re.DOTALL
    ):
        cv, held_out = section.split(f"### Held-out {source} accuracy: ", 1)
        cv_score = cv.split("### Five-fold CV accuracy: ", 1)[1].splitlines()[0]
        retained = re.findall(
            r"^\| (\w+) \| \d+ \| ([\d.]+%) \| [\d.]+% \|$", cv, re.MULTILINE
        )
        majority = re.search(r"Majority-class baseline accuracy ([\d.]+%)", held_out)
        if not retained or majority is None:
            raise ValueError(f"Missing source metrics for {source}")
        rows.append(
            (
                source,
                cv_score,
                ", ".join(f"{name} {score}" for name, score in retained),
                held_out.splitlines()[0],
                majority[1],
            )
        )
    if {row[0] for row in rows} != {"arc_easy", "squad", "gsm8k"}:
        raise ValueError("Incomplete estimator holdout report")
    return _table(
        (
            "Held-out source",
            "Five-fold CV",
            "CV by retained source",
            "Held-out accuracy",
            "Held-out majority",
        ),
        rows,
    )


def _sensitivity(logs: tuple[list[dict[str, Any]], ...]) -> str:
    report = (RESULTS / "summary.md").read_text(encoding="utf-8")
    reason = re.search(
        rf"^\| {re.escape(SENSITIVITY_ITEM)} \| \d+ \| ([^|]+) \|$",
        report,
        re.MULTILINE,
    )
    if reason is None:
        raise ValueError("Missing v1 sensitivity reason")
    summaries = []
    for version, log in zip(("v1", "v2"), logs, strict=True):
        scores = []
        for system in ("neuroroute", "fixed_pipeline"):
            rows = [
                row
                for row in log
                if row["system"] == system and row["item_id"] != SENSITIVITY_ITEM
            ]
            scores.append(
                f"{SYSTEMS[system]} {sum(row['correct'] for row in rows)}/{len(rows)}"
            )
        summaries.append(f"{version} gives {' versus '.join(scores)}")
    return f"- **Sensitivity check.** The questionable GSM8K gold label `{SENSITIVITY_ITEM}` stays in the main table. {reason[1]} Excluding just that item, {' and '.join(summaries)}. [V1 sensitivity report](results/summary.md#sensitivity-analysis)"


def _replace_section(readme: str, name: str, content: str) -> str:
    begin, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    if readme.count(begin) != 1 or readme.count(end) != 1:
        raise ValueError(f"Expected one marker pair for {name}")
    left, remainder = readme.split(begin, 1)
    _, right = remainder.split(end, 1)
    return f"{left}{begin}\n\n{content}\n\n{end}{right}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update-readme", action="store_true")
    args = parser.parse_args()
    v1, v2 = _overall(RESULTS / "summary.csv"), _overall(V2_REPORT / "summary.csv")
    (count,) = {int(row["count"]) for summary in (v1, v2) for row in summary.values()}
    table = _table(
        (
            "Run",
            "System",
            "Accuracy",
            "Mean cost per query",
            "P95 latency",
            "Total tokens",
        ),
        [
            (version, name, *_metrics(summary[system], field))
            for version, summary, field in (
                ("v1 rescored", v1, "rescored_accuracy"),
                ("v2 frozen", v2, "accuracy"),
            )
            for system, name in SYSTEMS.items()
        ],
    )
    output = ROOT / "docs/results_table.md"
    output.parent.mkdir(exist_ok=True)
    output.write_text(table + "\n", encoding="utf-8", newline="\n")
    if args.update_readme:
        logs = tuple(
            _read_log(RESULTS / "raw" / f"{run}.jsonl") for run in (V1_ID, V2_ID)
        )
        readme = ROOT / "README.md"
        content = readme.read_text(encoding="utf-8")
        saved_sections = {
            "results-table": output.read_text(encoding="utf-8").strip(),
            "result-summary": f"Each system ran on the same {count} test items. In v2, NeuroRoute reached comparable accuracy at lower mean cost than the fixed pipeline. Its p95 latency was higher, and it used more total tokens.",
            "findings": _findings(logs[0]),
            "sample-limit": f"- **Small evaluation.** The {count}-item test set gives a limited view of quality and tail latency.",
            "holdout-results": _holdout_table(),
            "sensitivity": _sensitivity(logs),
        }
        for name, section in saved_sections.items():
            content = _replace_section(content, name, section)
        readme.write_text(content, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
