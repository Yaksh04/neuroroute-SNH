import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any


def parse_row(line: bytes, location: str) -> dict[str, Any]:
    try:
        row = json.loads(line)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid JSON at {location}") from error
    if not isinstance(row, dict):
        raise TypeError(f"Expected a JSON object at {location}")
    return row


def read_rows(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("rb") as stream:
        for number, line in enumerate(stream, start=1):
            if line.strip():
                yield parse_row(line, f"{path}:{number}")


def encode_row(row: dict[str, Any]) -> bytes:
    return (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
