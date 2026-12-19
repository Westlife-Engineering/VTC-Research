"""Hold every shard except library builds and core calibration until the core calibration
shards are complete and have passed their checks (E007's calibration gate for several fractions).

Thresholds are cut afterwards from all calibration images, so the gate changes no reading; it
only keeps test images off the cards while the calibration is incomplete or broken.

    python -m e008.gate                 # hold, check, release
    python -m e008.gate --check-only    # run the checks and write queue/gate-recheck.json
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import numpy as np

from .common import ARMS8, DATASETS, EXP, PY, R, budget, load, log  # noqa: F401  (also puts E007 on the path)
from e007.fleet import counts

CORE = "1"  # key prefix of the core wave's calibration shards
LIMIT = 2  # e007.fleet.requeue: a shard returns until it has failed LIMIT + 1 times


def cal_left():
    """Calibration shards that are pending, running or will be tried again."""
    state = counts()
    left = [n for d in ("pending", "active") for n in state[d] if n.startswith(f"{CORE}cal--")]
    return left + [n for n in state["failed"] if n.startswith(f"{CORE}cal--") and int(n.split(".")[1]) <= LIMIT]


def check_calibration():
    """Every product: the expected normal images, finite scores, one library and grid, the same
    fractions in every shard, the planned row count at every fraction, and a threshold that alarms
    on at most n // 20 calibration images."""
    from e007.data import Dataset
    problems, report = {}, {}
    for ds in DATASETS:
        expected = {}
        for s in Dataset(ds).cal:
            expected[s["category"]] = expected.get(s["category"], 0) + 1
        rows = {}
        for path in sorted((R / "out/score" / ds).glob("*/cal/*.jsonl")):
            if not path.name.startswith(f"{CORE}cal--"):
                continue
            if not (R / "queue/done" / f"{path.stem}.json").exists():
                continue
            for line in path.read_text().splitlines():
                rec = json.loads(line)
                rows.setdefault(rec["category"], []).append(rec)
        for cat, n in expected.items():
            got = rows.get(cat, [])
            if len(got) != n or len({r["id"] for r in got}) != n:
                problems[f"{ds}/{cat}"] = f"{len(got)} of {n} calibration images"
                continue
            ratios = sorted(got[0]["ratios"], key=int)
            score = np.array([[r["ratios"][d][arm]["yes"] - r["ratios"][d][arm]["no"] for d in ratios for arm in ARMS8]
                              for r in got])
            banks = {r["bank"] for r in got}
            grids = {(tuple(r["cells"]), r["n"]) for r in got}
            rank = (95 * n + 99) // 100
            cuts = np.sort(score, axis=0)[rank - 1]
            false = int(((score > cuts).sum(axis=0)).max())
            faults = []
            if not all(sorted(r["ratios"], key=int) == ratios for r in got):
                faults.append("fractions differ between shards")
            if not np.isfinite(score).all():
                faults.append("nonfinite score")
            if len(banks) != 1 or len(grids) != 1:
                faults.append(f"{len(banks)} libraries, {len(grids)} grids")
            if not all(r["ratios"][d]["k"] == budget(r["n"], int(d)) for r in got for d in ratios):
                faults.append("kept row count differs from round(N/d)")
            if false > n // 20:
                faults.append(f"calibration alarms {false} of {n}")
            if len({r["input_hash"] for r in got}) != n or any(r["vision_call"] != "library-sdpa-math" for r in got):
                faults.append("repeated input or another attention call")
            if faults:
                problems[f"{ds}/{cat}"] = "; ".join(faults)
            report[f"{ds}/{cat}"] = dict(n=n, cells=list(grids)[0][0] if len(grids) == 1 else None,
                                         kept={d: budget(got[0]["n"], int(d)) for d in ratios},
                                         max_alarms=false, thresholds=np.round(cuts, 4).tolist())
    return problems, report


def scheduler_alive():
    return subprocess.run(["pgrep", "-f", "e008[.]fleet run"], capture_output=True, text=True).stdout.strip() != ""


def check_only():
    problems, report = check_calibration()
    name = "gate-recheck.json" if (R / "queue/gate.json").exists() else "gate.json"
    (R / "queue" / name).write_text(json.dumps(dict(time=time.time(), problems=problems, calibration=report,
                                                     passed=not problems), indent=1, sort_keys=True))
    log("calibration checks", "passed" if not problems else "FAILED", f"{len(report)} products", *problems[:5])
    return 1 if problems else 0


def main():
    holding = R / "queue/holding"
    holding.mkdir(parents=True, exist_ok=True)
    held = 0
    for p in sorted((R / "queue/pending").glob("*.json")):
        if p.name[0] not in "01":
            os.rename(p, holding / p.name)
            held += 1
    log("gate holding", held, "shards")
    while True:
        left = cal_left()
        if not left:
            break
        time.sleep(5)
    problems, report = check_calibration()
    (R / "queue/gate.json").write_text(json.dumps(dict(time=time.time(), problems=problems, calibration=report,
                                                       released=not problems), indent=1, sort_keys=True))
    if problems:
        log("gate NOT released:", *problems)
        return 1
    for p in sorted(holding.glob("*.json")):
        os.rename(p, R / "queue/pending" / p.name)
    log("gate released", len(list(holding.glob("*.json"))), "held shards remain;", "test shards pending",
        len(list((R / "queue/pending").glob("*test--*.json"))))
    for _ in range(20):  # a scheduler that is alive may be on its way out: look again for a minute
        if not scheduler_alive():
            with (R / "logs" / f"fleet-{int(time.time())}.log").open("ab") as fp:
                subprocess.Popen([str(PY), "-B", "-u", "-m", "e008.fleet", "run"], cwd=EXP, stdout=fp,
                                 stderr=subprocess.STDOUT, start_new_session=True)
            log("gate restarted the scheduler")
            break
        time.sleep(3)
    return 0


if __name__ == "__main__":
    sys.exit(check_only() if "--check-only" in sys.argv[1:] else main())
