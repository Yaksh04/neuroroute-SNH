import argparse
import json
import os
from dataclasses import asdict

from neuroroute.orchestrator import run_query


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a query and print its complete trace."
    )
    parser.add_argument("query", nargs="?", default="What is the capital of France?")
    parser.add_argument(
        "--attachment", action="append", help="Attachment MIME type, such as image/png."
    )
    parser.add_argument("--mock", action="store_true", help="Use mock LLM responses.")
    args = parser.parse_args()
    if not args.query.strip():
        parser.error("query must not be blank")
    if args.mock:
        os.environ["NEUROROUTE_MOCK"] = "1"
    trace = run_query(args.query, args.attachment)
    print(json.dumps(asdict(trace), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
