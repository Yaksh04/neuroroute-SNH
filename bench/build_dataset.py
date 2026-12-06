import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from random import Random

from neuroroute.planner import load_settings

from ._jsonl import encode_row, read_rows
from .scoring import AnswerType, infer_answer_type

DIFFICULTIES = ("easy", "moderate", "hard")
DATASET = Path("data/benchmark.jsonl")


@dataclass(frozen=True)
class BenchmarkItem:
    id: str
    difficulty_label: str
    question: str
    gold_answer: str
    answer_type: AnswerType
    gold_context_id: str | None
    source: str
    split: str = ""


def build_dataset(raw_dir: Path, output: Path, seed: int) -> list[BenchmarkItem]:
    sources: list[tuple[str, str, AnswerType | None]] = [
        ("easy_arc_subset.jsonl", "easy", "letter"),
        ("squad_subset.jsonl", "moderate", "text"),
        ("gsm8k_subset.jsonl", "hard", "numeric"),
    ]
    if (raw_dir / "easy_handmade.jsonl").is_file():
        sources.append(("easy_handmade.jsonl", "easy", None))
    items: dict[str, BenchmarkItem] = {}
    for filename, difficulty, answer_type in sources:
        for row in read_rows(raw_dir / filename):
            gold = str(row["gold_answer"]).strip()
            kind = answer_type or infer_answer_type(gold)
            item = BenchmarkItem(
                row["id"],
                difficulty,
                row["question"],
                gold,
                kind,
                row.get("gold_context_id"),
                row["source"],
            )
            if item.id in items:
                raise ValueError(f"Duplicate benchmark item ID {item.id!r}")
            items[item.id] = item
    result = stratify(list(items.values()), seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(b"".join(encode_row(asdict(item)) for item in result))
    return result


def stratify(items: list[BenchmarkItem], seed: int) -> list[BenchmarkItem]:
    """Allocate the nearest 60% overall, favoring strata with the largest remainder."""
    groups = {
        difficulty: sorted(
            (item for item in items if item.difficulty_label == difficulty),
            key=lambda item: item.id,
        )
        for difficulty in DIFFICULTIES
    }
    quotas = {label: divmod(3 * len(group), 5) for label, group in groups.items()}
    train_count = {label: quota[0] for label, quota in quotas.items()}
    extra = (3 * len(items) + 2) // 5 - sum(train_count.values())
    for label in sorted(quotas, key=lambda label: -quotas[label][1])[:extra]:
        train_count[label] += 1

    rng = Random(seed)
    assigned = []
    for label, group in groups.items():
        rng.shuffle(group)
        assigned.extend(
            replace(item, split="train" if index < train_count[label] else "test")
            for index, item in enumerate(group)
        )
    # Interleave strata so a short smoke run can exercise different types of questions.
    rng.shuffle(assigned)
    return assigned


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a stratified benchmark from local JSONL files."
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=DATASET)
    parser.add_argument("--settings", type=Path, default=Path("config/settings.yaml"))
    args = parser.parse_args()
    seed = load_settings(args.settings).benchmark_seed
    if seed is None:
        parser.error("benchmark_seed must be set in settings.yaml")
    items = build_dataset(args.raw_dir, args.output, seed)
    counts = Counter((item.split, item.difficulty_label) for item in items)
    for split in ("train", "test"):
        row = ", ".join(f"{label}={counts[split, label]}" for label in DIFFICULTIES)
        print(f"{split}: {row}")
    print(f"Wrote {len(items)} items to {args.output}")


if __name__ == "__main__":
    main()
