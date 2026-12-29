"""Digest-locked Real-IAD training catalog for the E002 pilot."""
from __future__ import annotations

import json
from pathlib import Path

from .config import REALIAD_DATA, digest, load_pilot


def load(data: Path = REALIAD_DATA, pilot: dict | None = None) -> dict:
    """Check the three frozen inputs against pilot.json and return the role=train rows.

    `splits.json.train` only marks which views the old S0 run had sampled; nothing is excluded by it.
    """
    data = Path(data)
    pilot = pilot or load_pilot()
    hashes = {name: digest(data / name) for name in ("lock.json", "catalog.jsonl", "splits.json")}
    if hashes["lock.json"] != pilot["data"]["lock_sha256"]:
        raise ValueError("lock.json differs from pilot.json")
    if hashes["catalog.jsonl"] != pilot["data"]["catalog_sha256"]:
        raise ValueError("catalog.jsonl differs from pilot.json")
    lock = json.loads((data / "lock.json").read_bytes())
    if (lock["schema"] != "realiad-s0-data-v1" or lock["dataset_revision"] != pilot["revisions"]["real_iad"]
            or lock["seed"] != pilot["seed"] or lock["files"]["catalog.jsonl"] != hashes["catalog.jsonl"]
            or lock["files"]["splits.json"] != hashes["splits.json"]):
        raise ValueError("lock.json does not describe these catalog and split files")
    exposed = set(json.loads((data / "splits.json").read_bytes())["train"])
    training = set(lock["training_categories"])
    rows = []
    with (data / "catalog.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["role"] != pilot["data"]["catalog_role"]:
                continue
            if row["category"] not in training:
                raise ValueError(f"training row outside the locked categories: {row['view_id']}")
            row["s0_exposed"] = row["view_id"] in exposed
            rows.append(row)
    return dict(rows=rows, training_categories=tuple(lock["training_categories"]), hashes=hashes,
                s0_train=len(exposed), dataset_root=lock["dataset_root"])


def index(rows) -> dict:
    return {row["view_id"]: row for row in rows}
