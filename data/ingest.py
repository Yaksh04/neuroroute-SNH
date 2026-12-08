import argparse
import json
from collections.abc import Iterator
from pathlib import Path

from neuroroute.retriever import DEFAULT_INDEX, Document, Retriever

DEFAULT_CORPUS = Path("data/corpus")


def read_documents(corpus: Path) -> Iterator[Document]:
    """Read local JSONL records with an ID and non-empty text."""
    for path in sorted(corpus.glob("*.jsonl")):
        yield from read_document_file(path)


def read_document_file(path: Path) -> Iterator[Document]:
    with path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, start=1):
            if line.strip():
                yield _read_document(line, f"{path}:{line_number}")


def _read_document(line: str, location: str) -> Document:
    try:
        raw = json.loads(line)
    except (ValueError, RecursionError) as error:
        raise ValueError(f"{location}: invalid JSON") from error
    if not isinstance(raw, dict) or not {"id", "text"} <= raw.keys():
        raise ValueError(f"{location}: expected a JSON object with id and text")

    source_id = raw.get("id")
    text = raw.get("text")
    if (
        isinstance(source_id, bool)
        or not isinstance(source_id, (str, int))
        or not str(source_id).strip()
    ):
        raise ValueError(f"{location}: id must be a non-empty string or an integer")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{location}: text must be a non-empty string")
    return Document(str(source_id).strip(), text)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Index locally supplied JSONL documents."
    )
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    args = parser.parse_args()
    try:
        Retriever.build(read_documents(args.corpus), args.index)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Saved FAISS index to {args.index}")


if __name__ == "__main__":
    main()
