"""Continue against an immutable, already registered discovery run.

The dataset copy and all new jobs are private to the child. Historical
trajectories and the superseded study's own headers always use the sealed
parent. Unit fixtures and non-continuation studies remain self-contained.
"""
from functools import lru_cache
import json
from pathlib import Path

from .config import EXP, digest


@lru_cache(maxsize=16)
def history(root):
    config = root / "provenance/initial.json"
    if not config.exists():
        return root
    cfg = json.loads(config.read_bytes())
    if not cfg["stage"].startswith("Tier 3 continuation,"):
        return root
    old = Path(cfg["parent"])
    assert old != root and old.parent == root.parent and old.resolve() == old
    assert cfg["parent_run_ids"] == [old.name] and cfg["run"] == str(root)
    link = json.loads((root/"acceptance/parent.json").read_bytes())
    record = EXP/"results/runs"/(old.name + ".json")
    assert link["record"] == digest(record) and link["parent"] == str(old)
    meta = json.loads(record.read_bytes())
    assert meta["run_id"] == old.name and meta["status"] == "passed"
    assert link["parent_manifest"] == digest(old/"MANIFEST.increment.sha256") == meta["acceptance"]["archive_sha256"]
    assert link["data"] == digest(root/"dataset/data/MANIFEST.sha256") == digest(old/"dataset/data/MANIFEST.sha256")
    assert link["data"] == meta["acceptance"]["manifest"]
    return old
