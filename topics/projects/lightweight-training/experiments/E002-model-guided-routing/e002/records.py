"""Append-only, resumable JSONL stores. A record is skipped when its key already has a passed entry."""
from __future__ import annotations

import json
import os
from pathlib import Path


class Store:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.keys: set[tuple] = set()
        self.counts: dict[str, int] = {}
        if self.path.exists():
            with self.path.open() as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row.get("status", "passed") == "passed":
                        key = tuple(row["key"])
                        if key in self.keys:
                            raise ValueError(f"duplicate passed record in {self.path}: {key}")
                        self.keys.add(key)
                        self.counts[row.get("arm", row.get("test", "?"))] = self.counts.get(row.get("arm", row.get("test", "?")), 0) + 1

    def has(self, *key) -> bool:
        return key in self.keys

    def put(self, key: tuple, record: dict, status: str = "passed") -> None:
        if status == "passed" and tuple(key) in self.keys:
            raise ValueError(f"{self.path} already holds a passed record for {tuple(key)}")
        row = dict(key=list(key), status=status, **record)
        with self.path.open("a") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        if status == "passed":
            self.keys.add(tuple(key))
            name = record.get("arm", record.get("test", "?"))
            self.counts[name] = self.counts.get(name, 0) + 1

    def all(self):
        if not self.path.exists():
            return
        with self.path.open() as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)
