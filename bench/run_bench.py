import argparse
import json
import os
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter, sleep
from typing import Any, BinaryIO

from openai import APIError

from neuroroute.baselines import run_always_large, run_always_small, run_fixed_pipeline
from neuroroute.cache import DiskCache
from neuroroute.config import load_config
from neuroroute.estimator.base import ESTIMATOR_NAMES, EstimatorName
from neuroroute.llm import LLMClient
from neuroroute.orchestrator import Orchestrator
from neuroroute.planner import PlannerSettings, load_settings
from neuroroute.types import BudgetSpec, CallStatus, ExecutionPlan, RunTotals, RunTrace

from ._jsonl import encode_row, parse_row, read_rows
from .build_dataset import DATASET, DIFFICULTIES, BenchmarkItem
from .scoring import score_prediction

_BASELINES = {
    "always_small": run_always_small,
    "always_large": run_always_large,
    "fixed_pipeline": run_fixed_pipeline,
}
SYSTEMS = (*_BASELINES, "neuroroute")
RAW_DIR = Path("results/raw")


def settings_fingerprint(settings: PlannerSettings) -> str:
    data = json.dumps(asdict(settings), sort_keys=True).encode("utf-8")
    return sha256(data).hexdigest()


def _recover_history(
    stream: BinaryIO, path: Path
) -> dict[tuple[str, str], dict[str, Any]]:
    """Recover a torn final write and keep every previously completed pair."""
    stream.seek(0)
    history = {}
    number = 0
    while True:
        offset = stream.tell()
        line = stream.readline()
        if not line:
            break
        number += 1
        if not line.endswith(b"\n"):
            try:
                row = parse_row(line, f"{path}:{number}")
            except ValueError:
                stream.truncate(offset)
                break
            stream.write(b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        else:
            row = parse_row(line, f"{path}:{number}")
        key = (row["system"], row["item_id"])
        if key in history:
            raise ValueError(f"Duplicate pair {key!r} in {path}")
        history[key] = row
    return history


def _predict(system: str, question: str, runtime: Orchestrator) -> RunTrace:
    started = perf_counter()
    try:
        if system == "neuroroute":
            return runtime.run_query(question)
        return _BASELINES[system](question, runtime=runtime)
    except APIError:
        # The shared client normally returns an api_error record after its retries.
        return RunTrace(
            question,
            ExecutionPlan([], BudgetSpec(0, 0, 0)),
            totals=RunTotals(
                latency_s=perf_counter() - started, latency_excl_backoff_s=None
            ),
            stop_reason="api_error",
        )


def _run_status(trace: RunTrace) -> CallStatus:
    if trace.final_answer:
        return "ok"
    if trace.stop_reason == "api_error":
        return "api_error"
    for results in [
        trace.node_results,
        *(attempt.node_results for attempt in reversed(trace.attempts)),
    ]:
        answer = results.get("llm")
        if answer is not None:
            return answer.status
    if trace.estimate is not None and trace.estimate.records:
        return trace.estimate.records[-1].status
    return "ok"


def _benchmark_row(
    item: BenchmarkItem,
    system: str,
    runtime: Orchestrator,
    run_id: str,
    judge: LLMClient | None,
) -> dict[str, Any]:
    trace = _predict(system, item.question, runtime)
    status = _run_status(trace)
    score = score_prediction(
        trace.final_answer,
        item.gold_answer,
        item.answer_type,
        status=status,
        question=item.question,
        judge=judge,
    )
    totals = trace.totals
    fresh_retries = [
        record.retry_count for record in trace.records if not record.cached
    ]
    estimate = asdict(trace.estimate) if trace.estimate is not None else None
    if estimate is not None:
        del estimate["records"]
    estimator = runtime.settings.estimator if system == "neuroroute" else None
    return {
        "run_id": run_id,
        "item_id": item.id,
        "system": system,
        "settings_sha256": settings_fingerprint(runtime.settings),
        "difficulty_label": item.difficulty_label,
        "split": item.split,
        "prediction": trace.final_answer,
        "gold_answer": item.gold_answer,
        "correct": score.correct,
        "scoring_method": score.method,
        "confidence": trace.confidence,
        "run_status": status,
        "stop_reason": trace.stop_reason,
        "escalations": [
            {"rung": attempt.next_rung, "failure_reason": attempt.failure_reason}
            for attempt in trace.attempts
            if attempt.next_rung is not None
        ],
        "nodes": [asdict(node) for node in trace.node_metrics],
        "calls": [
            {
                key: value
                for key, value in asdict(record).items()
                if key != "raw_failure_text"
            }
            for record in trace.records
        ],
        "retry_count": None
        if None in fresh_retries
        or (not trace.records and trace.stop_reason == "api_error")
        else sum(count for count in fresh_retries if count is not None),
        "estimate": estimate,
        "estimator": estimator,
        "estimator_used": "prompted"
        if trace.estimate is not None and trace.estimate.fallback_used
        else estimator,
        "plans": [asdict(attempt.plan) for attempt in trace.attempts]
        or [asdict(trace.plan)],
        "configured_budget": asdict(runtime.settings.risk_budgets[trace.estimate.risk])
        if trace.estimate is not None
        else None,
        "estimator_cost_usd": totals.estimator_cost_usd,
        "estimator_latency_s": totals.estimator_latency_s,
        "estimator_latency_excl_backoff_s": totals.estimator_latency_excl_backoff_s,
        "total_cost_usd": totals.cost_usd,
        "total_latency_s": totals.latency_s,
        "latency_excl_backoff_s": totals.latency_excl_backoff_s,
        "total_tokens": totals.tokens_in + totals.tokens_out,
        "cached": any(record.cached for record in trace.records),
        "judge": asdict(score.judge_record) if score.judge_record is not None else None,
        "timestamp": datetime.now(UTC).isoformat(),
    }


def _used_tokens(row: dict[str, Any]) -> int:
    judge = row.get("judge")
    judge_tokens = 0
    if judge and not judge["cached"]:
        judge_tokens = (judge["tokens_in"] or 0) + (judge["tokens_out"] or 0)
    return row["total_tokens"] + judge_tokens


def run_benchmark(
    items: Sequence[BenchmarkItem],
    systems: Sequence[str],
    path: Path,
    runtimes: Mapping[str, Orchestrator],
    *,
    max_daily_tokens: int | None = None,
    sleep_between: float = 0.0,
    judge: LLMClient | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    written = skipped = 0
    with path.open("a+b") as stream:
        history = _recover_history(stream, path)
        fingerprints = {
            system: settings_fingerprint(runtimes[system].settings)
            for system in systems
        }
        if any(
            row.get("settings_sha256") not in (None, fingerprints[system])
            for (system, _), row in history.items()
            if system in fingerprints
        ):
            raise ValueError("Existing rows used different settings. Use a new run ID")
        if "neuroroute" in systems and any(
            row.get("estimator", "prompted")
            != runtimes["neuroroute"].settings.estimator
            for row in history.values()
            if row["system"] == "neuroroute"
        ):
            raise ValueError(
                "Existing NeuroRoute rows used a different estimator. Use a new run ID"
            )
        used = sum(_used_tokens(row) for row in history.values())
        pairs = ((system, item) for item in items for system in systems)
        try:
            for system, item in pairs:
                key = (system, item.id)
                if key in history:
                    saved = history[key]
                    if (
                        saved["split"],
                        saved["difficulty_label"],
                        saved["gold_answer"],
                    ) != (
                        item.split,
                        item.difficulty_label,
                        item.gold_answer,
                    ):
                        raise ValueError(
                            f"Benchmark data changed for {item.id!r}; use a different run ID"
                        )
                    skipped += 1
                    continue
                if max_daily_tokens is not None and used >= max_daily_tokens:
                    print(
                        f"Token cap reached ({used:,}/{max_daily_tokens:,}). "
                        f"Resume with --run-id {path.stem} and raise or omit --max-daily-tokens."
                    )
                    break
                if written and sleep_between:
                    # Pacing happens before any trace or request timer starts.
                    sleep(sleep_between)
                row = _benchmark_row(item, system, runtimes[system], path.stem, judge)
                stream.write(encode_row(row))
                stream.flush()
                os.fsync(stream.fileno())
                history[key] = row
                written += 1
                used += _used_tokens(row)
                print(
                    f"{system} {item.id} {row['run_status']} "
                    f"{'correct' if row['correct'] else 'incorrect'} tokens={_used_tokens(row)}"
                )
        except KeyboardInterrupt:
            print(
                f"Interrupted. Resume with --run-id {path.stem} and the same filters."
            )

    counts = Counter(row["run_status"] for row in history.values())
    print(
        f"{path}: {written} new, {skipped} skipped, {len(history)} saved, {used:,} tokens used"
    )
    fast_rows = [
        row
        for row in history.values()
        if row.get("estimator") == "fast" and row.get("estimate") is not None
    ]
    if fast_rows:
        fallbacks = sum(row["estimate"]["fallback_used"] for row in fast_rows)
        print(
            f"Fast estimator fallback rate: {fallbacks}/{len(fast_rows)} ({fallbacks / len(fast_rows):.1%})"
        )
    print(
        ", ".join(
            f"{status}={counts[status]}"
            for status in ("ok", "parse_failed", "api_error")
        )
    )


def _make_runtimes(
    systems: Sequence[str],
    run_id: str,
    use_judge: bool,
    estimator: EstimatorName | None = None,
    fresh_cache: Path | None = None,
    settings_path: Path | None = None,
    warm_retriever: bool = False,
) -> tuple[dict[str, Orchestrator], LLMClient | None]:
    registry = load_config()
    settings = (
        load_settings() if settings_path is None else load_settings(settings_path)
    )
    if estimator is not None:
        settings = replace(settings, estimator=estimator)
    cache_dir = Path("data/cache/bench") / run_id
    if fresh_cache is not None:
        original = cache_dir.resolve()
        cache_dir = fresh_cache.resolve()
        if cache_dir.is_relative_to(original) or original.is_relative_to(cache_dir):
            raise ValueError(
                "--fresh-cache must be separate from the original run cache"
            )
        cache_dir.mkdir(parents=True, exist_ok=True)
        if any(cache_dir.iterdir()):
            raise ValueError(f"--fresh-cache directory must be empty: {cache_dir}")
    base = Orchestrator(
        LLMClient(registry, DiskCache(cache_dir / f"{systems[0]}.sqlite3")), settings
    )
    if warm_retriever:
        from neuroroute.retriever import Retriever

        retriever = Retriever.load()
        retriever.embed_queries(["Local index warmup"])
        base = replace(base, retriever=retriever)
    runtimes = {systems[0]: base}
    for system in systems[1:]:
        client = LLMClient(registry, DiskCache(cache_dir / f"{system}.sqlite3"))
        runtimes[system] = replace(base, client=client)
    judge = (
        LLMClient(registry, DiskCache(cache_dir / "judge.sqlite3"))
        if use_judge
        else None
    )
    return runtimes, judge


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the NeuroRoute benchmark and append resumable JSONL results."
    )
    parser.add_argument("--split", choices=("test", "train", "all"), default="test")
    parser.add_argument("--systems", default=",".join(SYSTEMS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--difficulty", choices=DIFFICULTIES)
    parser.add_argument(
        "--run-id", default=datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    )
    parser.add_argument("--max-daily-tokens", type=int)
    parser.add_argument("--sleep-between", type=float, default=0.0)
    parser.add_argument("--use-judge", action="store_true")
    parser.add_argument(
        "--fresh-cache",
        type=Path,
        metavar="DIR",
        help="Store responses in a separate empty directory",
    )
    parser.add_argument(
        "--estimator",
        choices=ESTIMATOR_NAMES,
        help="Override the NeuroRoute estimator in settings.yaml",
    )
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--settings", type=Path, help="Use a frozen settings YAML file")
    parser.add_argument(
        "--warm-retriever",
        action="store_true",
        help="Load the local index before timing",
    )
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    args = parser.parse_args()
    systems = tuple(dict.fromkeys(name.strip() for name in args.systems.split(",")))
    if any(name not in SYSTEMS for name in systems):
        parser.error(
            f"--systems must be a comma-separated selection of {', '.join(SYSTEMS)}"
        )
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_id):
        parser.error(
            "--run-id must start with a letter or digit and use letters, digits, - or _"
        )
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.max_daily_tokens is not None and args.max_daily_tokens < 1:
        parser.error("--max-daily-tokens must be positive")
    if not 0 <= args.sleep_between < float("inf"):
        parser.error("--sleep-between must be finite and nonnegative")

    items = [
        BenchmarkItem(**row)
        for row in read_rows(args.dataset)
        if (args.split == "all" or row["split"] == args.split)
        and (args.difficulty is None or row["difficulty_label"] == args.difficulty)
    ][: args.limit]
    if not items:
        parser.error("No benchmark items match these filters")
    try:
        runtimes, judge = _make_runtimes(
            systems,
            args.run_id,
            args.use_judge,
            args.estimator,
            args.fresh_cache,
            args.settings,
            args.warm_retriever,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    run_benchmark(
        items,
        systems,
        args.raw_dir / f"{args.run_id}.jsonl",
        runtimes,
        max_daily_tokens=args.max_daily_tokens,
        sleep_between=args.sleep_between,
        judge=judge,
    )


if __name__ == "__main__":
    main()
