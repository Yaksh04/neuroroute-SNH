import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from neuroroute.cache import DiskCache
from neuroroute.config import ConfigError, load_config
from neuroroute.llm import LLMClient
from neuroroute.nodes.llm_node import LLMNode, build_llm_nodes


def run_tier(node: LLMNode, question: str) -> dict[str, object]:
    observation: dict[str, object] = {"question": question, "tier": node.tier}
    try:
        result = node.run({"question": question}, {})
    except ConfigError as error:
        print(f"{node.tier}: status=api_error {error}")
        return {**observation, "status": "api_error", "error": str(error)}

    latency_s = sum(record.latency_s for record in result.records)
    cost_usd = sum(record.cost_usd for record in result.records)
    complete_usage = all(
        record.tokens_in is not None and record.tokens_out is not None
        for record in result.records
    )
    cost_label = "cost" if complete_usage else "known_cost"
    print(f"{node.tier}: status={result.status} answer={result.output!r}")
    print(
        f"  confidence={result.extra['confidence']} json_valid={result.extra['json_valid']} "
        f"latency={latency_s * 1000:.2f} ms {cost_label}=${cost_usd:.8f}"
    )
    for attempt, record in enumerate(result.records, start=1):
        finish_reason = record.finish_reason or "unknown"
        truncated = (
            "unknown"
            if record.finish_reason is None
            else str(record.finish_reason == "length")
        )
        print(
            f"  attempt={attempt} status={record.status} finish_reason={finish_reason} truncated={truncated}"
        )
        if record.raw_failure_text is not None:
            preview = record.raw_failure_text[:240]
            suffix = "..." if len(record.raw_failure_text) > len(preview) else ""
            print(f"  raw_failure_text={preview!r}{suffix}")
    return {
        **observation,
        "status": result.status,
        "answer": result.output,
        **result.extra,
        "calls": [asdict(record) for record in result.records],
        "latency_s": latency_s,
        "cost_usd": cost_usd,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask each configured tier one question."
    )
    parser.add_argument("question", nargs="?", default="What is the capital of France?")
    parser.add_argument("--max-tokens", type=int, help="Override the tier token cap.")
    parser.add_argument(
        "--results", type=Path, help="Append observations to a JSONL file."
    )
    args = parser.parse_args()
    if not args.question.strip():
        parser.error("question must not be blank")
    if args.max_tokens is not None and args.max_tokens < 1:
        parser.error("--max-tokens must be positive")

    had_error = False
    with TemporaryDirectory() as temporary:
        client = LLMClient(
            load_config(), DiskCache(Path(temporary) / "responses.sqlite3")
        )
        for node in build_llm_nodes(client, max_tokens=args.max_tokens).values():
            observation = run_tier(node, args.question)
            if args.results is not None:
                with args.results.open("a", encoding="utf-8") as log:
                    log.write(json.dumps(observation) + "\n")
            had_error = had_error or observation["status"] != "ok"
    if had_error:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
