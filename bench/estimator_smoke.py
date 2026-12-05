import argparse
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from typing import Any

from neuroroute.cache import DiskCache
from neuroroute.config import load_config
from neuroroute.estimator import Estimator
from neuroroute.estimator.heuristic import HeuristicEstimator
from neuroroute.estimator.prompted import PromptedEstimator
from neuroroute.llm import LLMClient

CASES = Path("data/estimator-smoke.jsonl")
ESTIMATORS = ("heuristic", "prompted")


def _timed_estimate(estimator: Estimator, query: str) -> dict[str, Any]:
    started = perf_counter()
    output = estimator.estimate(query)
    elapsed_s = perf_counter() - started
    return {**asdict(output), "wall_s": elapsed_s}


def run_smoke(results: Path, pause_s: float) -> None:
    cases = [
        json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines()
    ]
    with (
        TemporaryDirectory() as temporary,
        results.open("x", encoding="utf-8") as log,
    ):
        client = LLMClient(
            load_config(), DiskCache(Path(temporary) / "responses.sqlite3")
        )
        heuristic = HeuristicEstimator()
        prompted = PromptedEstimator(client)
        for index, case in enumerate(cases):
            if index and pause_s:
                sleep(pause_s)
            baseline = _timed_estimate(heuristic, case["query"])
            estimate = _timed_estimate(prompted, case["query"])
            observation = {**case, "heuristic": baseline, "prompted": estimate}
            log.write(json.dumps(observation) + "\n")
            log.flush()
            call = estimate["records"][0]
            print(
                f"{case['id']} {call['status']} {call['latency_s']:.3f} s ${call['cost_usd']:.8f}",
                flush=True,
            )


def _label(estimate: dict[str, Any]) -> str:
    retrieval = "yes" if estimate["needs_retrieval"] else "no"
    tool = "yes" if estimate["needs_tool"] else "no"
    return f"{estimate['difficulty']:.2f} / {estimate['risk']} / {retrieval} / {tool}"


def _mismatches(observation: dict[str, Any], estimator: str) -> list[str]:
    output = observation[estimator]
    return [
        f"`{field}` expected `{value}`, got `{output[field]}`"
        for field, value in observation["expected"].items()
        if output[field] != value
    ]


def write_notes(results: Path, notes: Path) -> None:
    rows = [
        json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()
    ]
    calls = [row["prompted"]["records"][0] for row in rows]
    completed = sum(call["status"] == "ok" for call in calls)
    matched = {
        name: sum(not _mismatches(row, name) for row in rows) for name in ESTIMATORS
    }
    latencies = [call["latency_s"] * 1000 for call in calls]
    costs = [call["cost_usd"] for call in calls]
    heuristic_ms = mean(row["heuristic"]["wall_s"] * 1000 for row in rows)
    heuristic_calls = sum(len(row["heuristic"]["records"]) for row in rows)
    lines = [
        "# Estimator smoke notes for the README",
        "",
        (
            f"Both estimators classified the same {len(rows)} hand-picked queries. "
            "Expected labels cover selected routing fields. This small smoke set measures label sanity and estimator overhead."
        ),
        "",
        f"- The prompted estimator used `{calls[0]['model']}` and returned {completed}/{len(rows)} estimates without fallback.",
        f"- Selected labels matched on {matched['heuristic']}/{len(rows)} queries for the heuristic and {matched['prompted']}/{len(rows)} for the prompted estimator.",
        f"- Prompted call latency averaged {mean(latencies):.1f} ms, with a median of {median(latencies):.1f} ms and a range of {min(latencies):.1f}–{max(latencies):.1f} ms. The heuristic averaged {heuristic_ms:.3f} ms locally.",
        f"- From recorded token usage and configured rates, prompted calls had an estimated mean cost of ${mean(costs):.8f} and a total recorded cost of ${sum(costs):.8f}. The heuristic made {heuristic_calls} model calls.",
        "",
        "Labels show difficulty, risk, retrieval, and tool in that order. Prompted latency comes from the call record and excludes pacing between queries.",
        "",
        "| Query | Category | Heuristic | Prompted | Call status | Prompted ms | Estimated USD |",
        "| --- | --- | --- | --- | --- | ---: | ---: |",
    ]
    for row, call, latency, cost in zip(rows, calls, latencies, costs, strict=True):
        lines.append(
            f"| {row['id']} | {row['category']} | {_label(row['heuristic'])} | "
            f"{_label(row['prompted'])} | {call['status']} | {latency:.1f} | {cost:.8f} |"
        )
    lines.extend(["", "## Label differences", ""])
    for row in rows:
        for name in ESTIMATORS:
            differences = _mismatches(row, name)
            if differences:
                lines.append(
                    f"- **{row['id']} ({name})** — " + ", ".join(differences) + "."
                )
    notes.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare both estimators on the smoke queries."
    )
    parser.add_argument(
        "--results", type=Path, default=Path("results/estimator-smoke.jsonl")
    )
    parser.add_argument(
        "--notes", type=Path, default=Path("results/estimator-smoke-notes.md")
    )
    parser.add_argument("--pause", type=float, default=0.0)
    args = parser.parse_args()
    if args.pause < 0:
        parser.error("--pause must be non-negative")
    run_smoke(args.results, args.pause)
    write_notes(args.results, args.notes)


if __name__ == "__main__":
    main()
