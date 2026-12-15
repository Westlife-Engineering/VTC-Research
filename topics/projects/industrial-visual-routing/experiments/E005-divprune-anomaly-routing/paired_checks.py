"""Product-level uncertainty and a few auxiliary paired comparisons, without model calls.

Use the same group draws, calibrated alarms and score interpolation as intervals.py.
Only the original VisA DY-ST criteria in PLAN determine whether DY advances.
"""

import argparse
import gzip
import json
import os
from pathlib import Path

import numpy as np

from intervals import (
    BATCH,
    METRICS,
    REPS,
    SEED,
    category_counts,
    groups_for,
    interval,
    multiplicities,
    ratio,
    split_by_category,
    stratum,
)
from protocol import VISUAL, hashfile, jobs, require
from summarize_results import ORDER, read, run, table


CONTRASTS = (("DY", "ST"), ("ST", "V"), ("AN", "V"), (VISUAL, "AN"))


def get_scores(ds, phase, folder, expected, methods):
    """Read only verified shards, project them to one raw alarm score per image and method."""
    rows = {r["id"]: r for r in jobs(ds, phase)[1]}
    scores = {i: {} for i in rows}
    for name, digest in expected.items():
        path = folder / "shards" / name
        require(hashfile(path) == digest, "different shard")
        with gzip.open(path) as f:
            for r in map(json.loads, f):
                m, i = r["arm"], r["id"]
                require(
                    r["phase"] == phase
                    and r["source"] == ds
                    and r["gold"] == rows[i]["gold"]
                    and r["category"] == rows[i]["category"]
                    and m not in scores[i],
                    "unexpected row",
                )
                scores[i][m] = r["yes"] - r["no"]
                if m == "AN":
                    scores[i][VISUAL] = max(r["anomaly"])
    require(all(set(v) == set(methods) for v in scores.values()), "incomplete image")
    return rows, scores


def estimates(ds, cal, ca, test, te, main, reps=REPS):
    methods = sorted({m for pair in CONTRASTS for m in pair})
    ca_groups, cg = split_by_category(cal)
    te_groups, tg = split_by_category(test)
    require(not cg & tg and set(ca_groups) == set(te_groups), "group leakage")
    ca_rng, te_rng = map(np.random.default_rng, np.random.SeedSequence(SEED).spawn(2))
    global_counts = np.zeros((reps + 1, len(methods), len(METRICS)))
    global_n = np.zeros((reps + 1, len(METRICS)))
    output = []

    def collect(cat, counts, n, pairs):
        rates = ratio(counts, n[:, None, :])
        for left, right in pairs:
            diff = rates[:, methods.index(left)] - rates[:, methods.index(right)]
            for j, metric in enumerate(METRICS):
                estimate = interval(diff[0, j], diff[1:, j])
                if cat == "ALL" and (left, right) == ("DY", "ST"):
                    require(
                        estimate == main["comparisons"]["ST"][metric], "primary interval reproduction failed"
                    )
                lo, hi = estimate["interval_95"] or (None, None)
                output.append(
                    dict(
                        dataset=ds,
                        category=cat,
                        left=left,
                        right=right,
                        metric=metric,
                        n=int(n[0, j]),
                        difference=estimate["difference"],
                        low=lo,
                        high=hi,
                        valid=estimate["valid_repetitions"],
                    )
                )

    for cat in sorted(ca_groups):
        ci, ti = ca_groups[cat], te_groups[cat]
        yc = groups_for([cal[i] for i in ci])
        yt = groups_for([test[i] for i in ti])
        labels = np.asarray([stratum(test[i]) for i in ti])
        cal_values = np.array([[ca[i][m] for i in ci] for m in methods])
        test_values = np.array([[te[i][m] for i in ti] for m in methods])
        local_counts = np.zeros_like(global_counts)
        local_n = np.zeros_like(global_n)
        for begin in range(0, reps + 1, BATCH):
            end = min(reps + 1, begin + BATCH)
            n = end - begin - int(begin == 0)
            w, z = multiplicities(yc, ca_rng, n), multiplicities(yt, te_rng, n)
            if not begin:
                w = np.vstack([np.ones(len(ci), dtype=np.int32), w])
                z = np.vstack([np.ones(len(ti), dtype=np.int32), z])
            for j in range(len(methods)):
                k, den = category_counts(cal_values[j], test_values[j], labels, w, z)
                local_counts[begin:end, j] = k
                local_n[begin:end] = den
        global_counts += local_counts
        global_n += local_n
        collect(cat, local_counts, local_n, CONTRASTS[:1])
    collect("ALL", global_counts, global_n, CONTRASTS)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=ORDER, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ds = args.dataset
    root = Path(os.environ["R"]).resolve()
    c, t, a = [run(root, role + "-" + ds) for role in ("cal", "test", "analysis")]
    require(read(a / "verified.json")["sha256"] == hashfile(a / "intervals.json"), "missing accepted intervals")
    doc = read(a / "intervals.json")
    require(
        doc["calibration_sha256"] == hashfile(c / "result.json")
        and doc["seed"] == SEED
        and doc["repetitions"] == REPS
        and doc["dataset"] == ds,
        "unexpected main bootstrap inputs",
    )
    cal, ca = get_scores(ds, "cal", c, doc["cal_shards"], doc["points"])
    test, te = get_scores(ds, "test", t, doc["test_shards"], doc["points"])
    data = estimates(ds, cal, ca, test, te, doc)
    table(args.out, data)
    print(ds, len(data), hashfile(args.out), "DY-ST matches main intervals exactly")


if __name__ == "__main__":
    main()
