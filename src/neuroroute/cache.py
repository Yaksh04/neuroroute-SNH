import json
import sqlite3
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from .types import CallRecord


def make_cache_key(*parts: object) -> str:
    payload = json.dumps(parts, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode("utf-8")).hexdigest()


class DiskCache:
    def __init__(self, path: str | Path = "data/cache/responses.sqlite3") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS responses (
                    key TEXT PRIMARY KEY,
                    text TEXT NOT NULL,
                    record TEXT NOT NULL
                )
                """
            )

    def get(self, key: str) -> tuple[str, CallRecord] | None:
        with closing(sqlite3.connect(self.path)) as connection:
            row = connection.execute(
                "SELECT text, record FROM responses WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        text, record = row
        return text, CallRecord(**json.loads(record))

    def put(self, key: str, text: str, record: CallRecord) -> None:
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute(
                "INSERT INTO responses VALUES (?, ?, ?) ON CONFLICT(key) DO NOTHING",
                (key, text, json.dumps(asdict(record))),
            )
