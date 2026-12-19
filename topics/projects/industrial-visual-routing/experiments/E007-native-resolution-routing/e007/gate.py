"""Hold the test shards until every calibration shard is complete and has passed its checks.

The workers prefer to continue with the product they are on, which would start a product's
test images while other products are still calibrating. This gate keeps the planned order
(normal library, calibration, test): test shards wait in ``queue/holding``; when no
calibration shard is pending, active or failed, the calibration records are checked and the
test shards are released. If the scheduler has already exited by then it is started again.

    python -m e007.gate                 # hold, check, release
    python -m e007.gate --check-only    # run the checks and write queue/gate-recheck.json; the queue
                                        # and the scheduler are not touched
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import numpy as np

from .common import ARMS, DATASETS, EXP, PY, R, log


def cal_left():
    names = []
    for state in ("pending", "active", "failed"):
        names += [p.name for p in (R / "queue" / state).glob("cal--*.json")]
    return names


def check_calibration():
    """Every product: the expected number of normal images, finite scores, one grid and budget,
    one library, a threshold that alarms on at most n // 20 calibration images, and a full
    input that does not call most normal images defective."""
    from .data import Dataset
    problems, report = [], {}
    for ds in DATASETS:
        expected = {}
        for s in Dataset(ds).cal:
            expected[s["category"]] = expected.get(s["category"], 0) + 1
        rows = {}
        for path in sorted((R / "out" / ds).glob("*/cal/*.jsonl")):
            if not (R / "queue/done" / (path.name[:-6] + ".json")).exists():
                continue
            for line in path.read_text().splitlines():
                rec = json.loads(line)
                rows.setdefault(rec["category"], []).append(rec)
        for cat, n in expected.items():
            got = rows.get(cat, [])
            if len(got) != n:
                problems.append(f"{ds}/{cat}: {len(got)} of {n} calibration images")
                continue
            score = np.array([[r["yes"][a] - r["no"][a] for a in ARMS] for r in got])
            banks = {r["bank"] for r in got}
            grids = {(tuple(r["cells"]), r["n"], r["k"]) for r in got}
            rank = (95 * n + 99) // 100
            cuts = np.sort(score, axis=0)[rank - 1]
            false = (score > cuts).sum(axis=0)
            ties = (score == cuts).sum(axis=0)
            yes = float((score[:, -1] >= 0).mean())
            if not np.isfinite(score).all():
                problems.append(f"{ds}/{cat}: nonfinite score")
            if len(banks) != 1 or len(grids) != 1:
                problems.append(f"{ds}/{cat}: {len(banks)} libraries, {len(grids)} grids")
            if (false > n // 20).any() or (ties < 1).any():
                problems.append(f"{ds}/{cat}: calibration alarms {false.tolist()} ties {ties.tolist()} (n={n})")
            if yes > 0.5:
                problems.append(f"{ds}/{cat}: the full input answers Yes on most normal images")
            report[f"{ds}/{cat}"] = dict(n=n, cells=list(grids)[0][0] if len(grids) == 1 else None,
                                         kept=list(grids)[0][2] if len(grids) == 1 else None,
                                         alarms=false.tolist(), ties=ties.tolist(),
                                         full_input_yes_rate=yes, thresholds=cuts.round(4).tolist())
    return problems, report


def scheduler_alive():
    return subprocess.run(["pgrep", "-f", "e007[.]fleet run"], capture_output=True, text=True).stdout.strip() != ""


def check_only():
    problems, report = check_calibration()
    name = "gate-recheck.json" if (R / "queue" / "gate.json").exists() else "gate.json"
    (R / "queue" / name).write_text(json.dumps(dict(time=time.time(), problems=problems, calibration=report,
                                                     passed=not problems), indent=1, sort_keys=True))
    log("calibration checks", "passed" if not problems else "FAILED", f"{len(report)} products", *problems[:5])
    return 1 if problems else 0


def main():
    holding = R / "queue/holding"
    holding.mkdir(parents=True, exist_ok=True)
    for p in sorted((R / "queue/pending").glob("test--*.json")):
        os.rename(p, holding / p.name)
    log("gate holding", len(list(holding.glob("*.json"))), "test shards")
    while True:
        left = cal_left()
        if not left:
            break
        time.sleep(5)
    problems, report = check_calibration()
    record = dict(time=time.time(), problems=problems, calibration=report, released=not problems)
    (R / "queue" / "gate.json").write_text(json.dumps(record, indent=1, sort_keys=True))
    if problems:
        log("gate NOT released:", *problems)
        return 1
    for p in sorted(holding.glob("test--*.json")):
        os.rename(p, R / "queue/pending" / p.name)
    log("gate released test shards:", len(list((R / "queue/pending").glob("test--*.json"))))
    if not scheduler_alive():
        with (R / "logs" / f"fleet-{int(time.time())}.log").open("ab") as fp:
            subprocess.Popen([str(PY), "-B", "-u", "-m", "e007.fleet", "run"], cwd=EXP, stdout=fp,
                             stderr=subprocess.STDOUT, start_new_session=True)
        log("gate restarted the scheduler")
    return 0


if __name__ == "__main__":
    sys.exit(check_only() if "--check-only" in sys.argv[1:] else main())
