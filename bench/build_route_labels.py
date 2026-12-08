import argparse
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from neuroroute.estimator.base import RouteClass

from ._jsonl import encode_row, read_rows
from .build_dataset import DATASET, BenchmarkItem

ROUTE_LABELS = Path("data/route_labels.jsonl")
_BASELINE_ROUTES: dict[str, RouteClass] = {
    "always_small": "direct_small",
    "fixed_pipeline": "rag_medium",
}


@dataclass(frozen=True)
class RouteLabel:
    item_id: str
    question: str
    source: str
    split: str
    route: RouteClass
    selected_system: str | None = None


def build_route_labels(
    logs: Sequence[Path],
    dataset: Path = DATASET,
    output: Path = ROUTE_LABELS,
    *,
    include_large: bool = False,
    merge_verify: bool = False,
) -> list[RouteLabel]:
    items = {row["id"]: BenchmarkItem(**row) for row in read_rows(dataset)}
    routes = dict(_BASELINE_ROUTES)
    if include_large:
        routes["always_large"] = "hard_verify"
    order = {name: index for index, name in enumerate(routes)}
    observed: dict[str, set[str]] = defaultdict(set)
    successes: dict[str, list[tuple[float, int, str]]] = defaultdict(list)
    for log in logs:
        for row in read_rows(log):
            item_id = row["item_id"]
            if row.get("split") != "train":
                raise ValueError(f"Only train rows are allowed in {log}: {item_id!r}")
            item = items.get(item_id)
            if item is None or item.split != "train":
                raise ValueError(f"{item_id!r} is not a train item in {dataset}")
            system = row["system"]
            if system not in routes:
                continue
            observed[item_id].add(system)
            if row["correct"]:
                successes[item_id].append(
                    (row["total_cost_usd"], order[system], system)
                )

    if not observed:
        raise ValueError("No eligible baseline rows were found")
    labels = []
    for item_id, systems in sorted(observed.items()):
        missing = _BASELINE_ROUTES.keys() - systems
        if missing:
            raise ValueError(
                f"Missing baseline results for {item_id!r}: {', '.join(sorted(missing))}"
            )
        winner = min(successes[item_id], default=None)
        selected = winner[2] if winner is not None else None
        item = items[item_id]
        route = routes[selected] if selected is not None else "hard_verify"
        if merge_verify and route != "direct_small":
            route = "needs_retrieval"
        labels.append(
            RouteLabel(
                item_id,
                item.question,
                item.source,
                item.split,
                route,
                selected,
            )
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(b"".join(encode_row(asdict(label)) for label in labels))
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build route labels from train-only benchmark logs."
    )
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, default=ROUTE_LABELS)
    parser.add_argument("--include-large", action="store_true")
    parser.add_argument(
        "--merge-verify",
        action="store_true",
        help="Merge RAG and verify into the needs_retrieval class",
    )
    args = parser.parse_args()
    try:
        rows = build_route_labels(
            args.logs,
            args.dataset,
            args.output,
            include_large=args.include_large,
            merge_verify=args.merge_verify,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    counts = Counter(row.route for row in rows)
    print(
        f"Wrote {len(rows)} train labels to {args.output}: {dict(sorted(counts.items()))}"
    )


if __name__ == "__main__":
    main()
