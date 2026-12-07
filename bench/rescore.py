import argparse
from pathlib import Path
from typing import Any

from ._jsonl import encode_row, read_rows
from .scoring import AnswerType, score_prediction

RAW_DIR = Path("results/raw")


def _answer_type(row: dict[str, Any]) -> AnswerType:
    declared = row.get("answer_type")
    if declared in ("letter", "numeric", "text"):
        return declared
    method = row["scoring_method"]
    if method == "letter":
        return "letter"
    if method == "numeric":
        return "numeric"
    if method.startswith(("text_", "judge")) or row["run_status"] != "ok":
        # Failed runs are scored by their status before answer-type dispatch.
        return "text"
    raise ValueError(
        f"Cannot determine answer type for {row['item_id']!r} from {method!r}"
    )


def rescore(source: Path, output_dir: Path = RAW_DIR) -> Path:
    if source.suffix != ".jsonl" or source.name.endswith(".rescored.jsonl"):
        raise ValueError("Supply an original .jsonl benchmark log")
    output = output_dir / f"{source.stem}.rescored.jsonl"
    rows = []
    changes: dict[str, list[str]] = {}
    for row in read_rows(source):
        score = score_prediction(
            row["prediction"],
            row["gold_answer"],
            _answer_type(row),
            status=row["run_status"],
        )
        changed_items = changes.setdefault(row["system"], [])
        if score.correct != row["correct"]:
            changed_items.append(row["item_id"])
        rows.append(
            encode_row(
                {
                    **row,
                    "original_correct": row["correct"],
                    "correct": score.correct,
                    "scoring_method": score.method,
                }
            )
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.writelines(rows)
    for system, item_ids in sorted(changes.items()):
        suffix = f" ({', '.join(sorted(item_ids))})" if item_ids else ""
        print(f"{system}: {len(item_ids)} correctness changes{suffix}")
    print(f"Wrote {len(rows)} rows to {output}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rescore an original benchmark log with the current offline scorer."
    )
    parser.add_argument("log_file", type=Path)
    args = parser.parse_args()
    try:
        rescore(args.log_file)
    except (FileExistsError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
