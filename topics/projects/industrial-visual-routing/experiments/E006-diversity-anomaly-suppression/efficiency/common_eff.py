"""Shared identity and evidence helpers. Historical runs are read only."""
from pathlib import Path
from time import time
import csv
import json
import os
import platform
import subprocess
import sys
import uuid

from common6 import (HERE, R, ROOT, SNAP, DS, REV, ENGINE, cohort, csv_rows, digest, encode,
                     hashfile, keyset, load, p, put, require, run_dir, sha)

F = HERE / "efficiency"
X = HERE / "extension"
V = Path(os.environ["E005_HISTORY"])
U = Path(os.environ["U"])
PLAN = "e94e38cb565087ef537c687cf0d1b6981691bf89"
BASE = "f223ad9d2430ef4d6be8172a25ce22963d31f01d"
E4 = Path(os.environ["E4"])
E4_REV = "f789557a895dcb890323e91ca114c6b486b152f0"
TIMER = V / "inputs/timing.json"
TIME_SHA = "85da7cd86aa84018bddedf1f34cadcd057c244defe4e66743db69c1101519dd5"
S2_REV = "de3e6d497bc03e286c29fd79a3e443d76864a140"
HISTORIC = HERE / "results/execution.json"
ARM = ("D", "P24b", "P53-72463", "P61-36231", "P61-160510")
PRIMARY = ARM[-1]
ACTIONS = ("X_RO_2_FO", "X_RO_8_FO", "X_RO_2_LR", "X_OO_8_FO", "X_OO_8_FR", "A5_side_3")
assert __debug__ and U.parent == R / "efficiency" and ROOT == Path.cwd()


def command(*args, cwd=ROOT):
    return subprocess.check_output(args, cwd=cwd, text=True).strip()


def run_id():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-gpu41-" + uuid.uuid4().hex


def ref(path):
    path = Path(path)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=hashfile(path))


def receipt(path, data):
    return put(path, dict(experiment_id="E006", phase="efficiency", run_id=U.name,
                          utc=time(), command=[sys.executable, "-B", *sys.argv], **data), pretty=True)


def path_of(record):
    return Path(record["uri"].removeprefix("ssh://gpu41"))


def rows_csv(path, rows):
    rows = list(rows)
    with Path(path).open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def guard_path(tag):
    rec = load(HISTORIC)["files"][tag]
    file = path_of(rec)
    require(hashfile(file) == rec["sha256"] and file.stat().st_size == rec["size_bytes"], tag)
    manifest = load(file)
    assert manifest["tag"] == tag and manifest["run_id"] == run_dir(tag).name
    return manifest["members"]


def source_check(path, commit=BASE):
    path = Path(path).resolve()
    short = str(path.relative_to(ROOT))
    oid = command("git", "rev-parse", f"{commit}:{short}")
    require(command("git", "hash-object", short) == oid, "source not identical to " + commit + " " + short)
    return dict(commit=commit, git_blob=oid, **ref(path))
