"""One read-only verification pass per E005 snapshot before the first GPU job."""
import json
import os
import subprocess
from pathlib import Path

from protocol import DATASETS, HERE, LOCK, LOCK_SHA, hashfile, jobs, require, version


def main():
    require(hashfile(LOCK) == LOCK_SHA, "asset registry changed")
    meta = json.loads(LOCK.read_bytes())
    src, hist, snap, root, data = (Path(os.environ[x]) for x in
                                  ("SRC", "E005_HISTORY", "SNAP", "R", "DATA"))
    snap = snap.resolve(strict=True)
    require(root.resolve() == (Path.cwd() / ".tmp/e005").resolve() and
            snap.parent == root.resolve() / "code", "wrong root")
    result = {"code": version(), "files": {}, "datasets": {}}

    def verify(path, record):
        require(path.stat().st_size == record["bytes"] and hashfile(path) == record["sha256"],
                f"asset mismatch: {path}")
        result["files"][str(path)] = record["sha256"]

    for name, record in meta["models"]["7B"]["files"].items():
        verify(data / "Qwen2.5-VL-7B-Instruct" / name, record)
    for name, record in meta["s2prune"]["files"].items():
        verify(src / "s2prune" / name, record)
    require(subprocess.check_output(["git", "-C", str(src), "rev-parse", "HEAD"],
                                    text=True).strip() == meta["s2prune"]["revision"], "source drift")
    verify(hist / "s2.diff", meta["s2prune"]["patch"])
    verify(root / "inputs/7B-texts.json", meta["inputs"]["7B-texts.json"])
    require(hashfile(hist / "inputs/backend-protocol.json") ==
            "1380993af70bb7a4287ca1bdf94d737dbe9d014cea2c0bc54f9b70a65830e698", "wrong backend")
    for dataset in DATASETS:
        refs, rows = jobs(dataset, "cal")
        require(len(rows) == meta["data"][dataset]["splits"]["cal"], "wrong calibration")
        result["datasets"][dataset] = {k: [r["id"] for r in v] for k, v in refs.items()}
    for s in ("routing.py", "specs.py", "scoring.py", "engine.py"):
        path = (snap / "shared" / s).resolve(strict=True)
        require(path.parent == snap / "shared", "shared module outside snapshot")
        expected = ("e23032709d8bfe96d19b90c5337d96b9a5578123aabd62bbd9de16df1388856b"
                    if s == "engine.py" else hashfile(HERE.parents[1] / "shared" / s))
        require(hashfile(path) == expected, f"snapshot mismatch: {s}")
        result["files"][str(path)] = expected
    result["environment"] = hashfile(snap / "pip-freeze.txt")
    with (snap / "preflight.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, sort_keys=True, indent=2)
    print("Verified inputs and code", result["code"])


if __name__ == "__main__":
    main()
