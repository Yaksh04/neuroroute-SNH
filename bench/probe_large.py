import argparse
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from typing import Any

from neuroroute.config import load_config
from neuroroute.llm import LLMClient
from neuroroute.nodes.base import question_prompt
from neuroroute.nodes.llm_node import (
    _SYSTEM_PROMPT,
    _json_instructions,
    _parse_response,
)

from ._jsonl import encode_row, read_rows
from .analyze import _table
from .build_dataset import DATASET, BenchmarkItem
from .scoring import score_prediction

OUTPUT = Path("results/probe_large.jsonl")
_CONDITIONS = (("large", "current"), ("large", "reasoning_first"), ("small", "current"))


def _probe_call(
    client: LLMClient, item: BenchmarkItem, tier: str, schema: str, max_tokens: int
) -> dict[str, Any]:
    model = client.get_model(tier)
    output_schema = "reasoning_first" if schema == "reasoning_first" else "answer_first"
    instructions = _json_instructions(output_schema)
    text, record = client.generate(
        tier,
        [
            {"role": "system", "content": f"{_SYSTEM_PROMPT}\n\n{instructions}"},
            {
                "role": "user",
                "content": question_prompt({"question": item.question}, {}),
            },
        ],
        temperature=0.0,
        max_tokens=max_tokens,
        json_mode=model.json_mode,
        use_cache=False,
    )
    status = record.status
    parsed = None
    if status == "ok":
        parsed = _parse_response(text, strict=model.json_mode, schema=output_schema)
        if parsed is None:
            status = "parse_failed"
    prediction = parsed.answer if parsed is not None else ""
    score = score_prediction(
        prediction, item.gold_answer, item.answer_type, status=status
    )
    telemetry = asdict(record)
    del telemetry["raw_failure_text"]
    return {
        **telemetry,
        "item_id": item.id,
        "split": item.split,
        "tier": tier,
        "schema": schema,
        "max_tokens": max_tokens,
        "prediction": prediction,
        "gold_answer": item.gold_answer,
        "correct": score.correct,
        "run_status": status,
        "latency_excl_backoff_s": max(0.0, record.latency_s - record.backoff_seconds)
        if record.backoff_seconds is not None
        else None,
    }


def run_probe(
    client: LLMClient,
    items: Sequence[BenchmarkItem],
    output: Path = OUTPUT,
    *,
    max_tokens: int = 2048,
) -> None:
    for item in items:
        if item.split != "train":
            raise ValueError(
                f"Probe accepts train items only: {item.id!r} has split {item.split!r}"
            )
        if (
            item.difficulty_label != "hard"
            or item.source != "gsm8k"
            or item.answer_type != "numeric"
        ):
            raise ValueError(f"Probe requires hard GSM8K items: {item.id!r}")
    if not items:
        raise ValueError("Probe requires at least one item")
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")

    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with output.open("wb") as stream:
        for item in items:
            for tier, schema in _CONDITIONS:
                row = _probe_call(client, item, tier, schema, max_tokens)
                stream.write(encode_row(row))
                stream.flush()
                rows.append(row)
    print(_summary(rows))
    print(f"Wrote {len(rows)} calls to {output}")


def _summary(rows: list[dict[str, Any]]) -> str:
    details = []
    for tier, schema in _CONDITIONS:
        group = [row for row in rows if row["tier"] == tier and row["schema"] == schema]
        tokens = [
            row["completion_tokens"]
            for row in group
            if row["completion_tokens"] is not None
        ]
        details.append(
            (
                tier,
                schema,
                len(group),
                sum(row["correct"] for row in group),
                sum(row["finish_reason"] == "length" for row in group),
                mean(tokens) if tokens else None,
                mean(row["cost_usd"] for row in group),
                mean(row["latency_s"] for row in group),
            )
        )
    return _table(
        (
            "Tier",
            "Schema",
            "Items",
            "Correct",
            "Length-limited",
            "Mean completion tokens",
            "Mean cost (USD)",
            "Mean latency (s)",
        ),
        details,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare large-tier answer schemas on hard training items."
    )
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--split", choices=("train",), default="train")
    parser.add_argument("--limit", type=int, default=15)
    parser.add_argument("--max-tokens", type=int, default=2048)
    args = parser.parse_args()
    if min(args.limit, args.max_tokens) < 1:
        parser.error("--limit and --max-tokens must be positive")
    items = [
        BenchmarkItem(**row)
        for row in read_rows(args.dataset)
        if row["split"] == args.split
        and row["difficulty_label"] == "hard"
        and row["source"] == "gsm8k"
    ][: args.limit]
    if not items:
        parser.error("No hard GSM8K training items found")
    run_probe(LLMClient(load_config()), items, args.output, max_tokens=args.max_tokens)


if __name__ == "__main__":
    main()
