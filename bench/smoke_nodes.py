import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from openai import APIError, APIStatusError

from neuroroute.cache import DiskCache
from neuroroute.config import load_config
from neuroroute.llm import LLMClient
from neuroroute.nodes.llm_node import LLMNode, build_llm_nodes


def run_tier(node: LLMNode, question: str) -> dict[str, object]:
    observation: dict[str, object] = {"question": question, "tier": node.tier}
    try:
        result = node.run({"question": question}, {})
    except (APIError, ValueError) as error:
        if isinstance(error, APIStatusError):
            observation.update(status_code=error.status_code, error_code=error.code)
        detail = str(error) if isinstance(error, ValueError) else type(error).__name__
        print(f"{node.tier}: {detail}")
        return {**observation, "error": detail}

    record = result.records[0]
    print(f"{node.tier}: {result.output!r}")
    print(
        f"  confidence={result.extra['confidence']} json_valid={result.extra['json_valid']} "
        f"latency={record.latency_s * 1000:.2f} ms cost=${record.cost_usd:.8f}"
    )
    return {
        **observation,
        "answer": result.output,
        **result.extra,
        "call": asdict(record),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask each configured tier one question."
    )
    parser.add_argument("question", nargs="?", default="What is the capital of France?")
    parser.add_argument(
        "--results", type=Path, help="Append observations to a JSONL file."
    )
    args = parser.parse_args()
    if not args.question.strip():
        parser.error("question must not be blank")

    had_error = False
    with TemporaryDirectory() as temporary:
        client = LLMClient(
            load_config(), DiskCache(Path(temporary) / "responses.sqlite3")
        )
        for node in build_llm_nodes(client).values():
            observation = run_tier(node, args.question)
            if args.results is not None:
                with args.results.open("a", encoding="utf-8") as log:
                    log.write(json.dumps(observation) + "\n")
            had_error = had_error or "error" in observation
    if had_error:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
