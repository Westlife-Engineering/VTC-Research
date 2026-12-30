"""T4 CPU replay. Skip the decoder if g16 falls below the donor normal median.

python -B -m e002.inc_exit --root Y --frozen X/summary/geom-frozen --out Y/summary/exit
Reads accepted geom-fuse scores and verifies the ungated decisions before reporting.
No images, model inference, token generation or measured timing.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_exit_stats, inc_fuse as f, inc_fuse_stats as stats, inc_geom_fuse as geom
from .inc_fuse import require
from .inc_exit_stats import ARMS, BASE, ROLES, compare, write_summary

# Last dimension throughout, always in this order.
FEATURES = ("core12.pool", "late4.pool", "g16", "h16")
CONTROLS = {("core12.pool", "m+g16"): "all28", ("late4.pool", "m+g16"): "all20",
            ("geometry", "g16"): "g16", ("core12.pool", "m"): "m28"}


def source(root, frozen, hashes):
    folder = root/"summary/geom-fuse"
    pairs, groups, manifest = f.cohort(root/"dataset/data", hashes)
    meta = json.loads(f.read(folder/"audit.json", hashes))
    require(meta["schema"] == geom.SCHEMA and meta["manifest"] == manifest
            and Path(meta["root"]).resolve() == root and Path(meta["frozen"]).resolve() == frozen,
            "F7 manifest, source or frozen path mismatch")
    raw = f.read(folder/"inputs.csv", hashes)
    require(f.sha(raw) == meta["sha"]["inputs.csv"], "changed F7 inputs")
    columns = {(s, k):{} for s in stats.SUPPORTS for k in FEATURES}
    for row in csv.DictReader(raw.decode().splitlines()):
        if row["key"] not in FEATURES:
            continue
        sup, pid = row["support"], row["pair_id"]
        column = columns[sup, row["key"]]
        require(pid not in column and row["support_view"] == pairs[pid]["support"][sup],
                "duplicate input or changed reference")
        column[pid] = float(row["v"]), float(row["n"])
    require(all(c.keys() == pairs.keys() for c in columns.values()), "incomplete F7 inputs")
    old, prior = geom.restore(frozen, pairs, groups, columns.keys(), hashes)
    for name in ("audit.json", "inputs.csv"):
        key = str(frozen/name)
        require(hashes[key] == meta["inputs"][key], "F7 frozen source changed")
    require(len(old) == 360 and set(Counter(p["product"] for p in old.values()).values()) == {20},
            "expected 20 frozen pairs per product")

    def array(cohort, data):
        x = np.array([[[data[s, k][pid] for k in FEATURES] for pid in sorted(cohort)]
                      for s in stats.SUPPORTS]).transpose(0, 1, 3, 2).copy()
        require(np.isfinite(x).all(), "nonfinite feature")
        return x
    return pairs, array(pairs, columns), old, array(old, prior), meta


def reference(folder, meta, hashes, pairs):
    """Only the four unaltered F7 controls. Verify scores, cuts and event bits separately."""
    raw = f.read(folder/"cases.csv", hashes)
    require(f.sha(raw) == meta["sha"]["cases.csv"], "changed F7 cases")
    expected = {}
    for r in csv.DictReader(raw.decode().splitlines()):
        arm = CONTROLS.get((r["arm"], r["method"]))
        if arm is None:
            continue
        pid, s = r["pair_id"], r["support"]
        p = pairs[pid]
        key = r["policy"], s, pid, arm
        require(key not in expected and r["support_view"] == p["support"][s] and
                all(r[k] == p[k] for k in ("product", "camera", "batch", "bin", "code")),
                "duplicate or misaligned F7 case")
        expected[key] = tuple(float(r[k]) for k in ("v","n","t10","t5","hit10","fp10","hit5","fp5"))
    require(len(expected) == 4 * len(CONTROLS) * len(pairs), "incomplete F7 controls")
    return expected


def cuts(values):
    """All normal donors count in the denominator, including forced No exits."""
    n = values.shape[1]
    kth = [n - 1 - n*t//100 for t in f.TARGETS]
    return np.partition(values, kth, axis=1)[:, kth]


def fit(train, test):
    """One held-out product. train is [draw, normal donor, feature], test [pair, V/N, feature]."""
    m, _, g, h = train.transpose(2, 0, 1)
    medg, medh = np.median(g, axis=1), np.median(h, axis=1)
    keep_g = test[None, ..., 2] >= medg[:, None, None]
    keep_h = test[None, ..., 3] >= medh[:, None, None]
    active_g, active_h = g >= medg[:, None], h >= medh[:, None]

    def combine(i):
        # Match F7's exact two-column population reductions, including precision at ties.
        donor = np.ascontiguousarray(train[..., [i, 2]])
        mean, sd = donor.mean(1), donor.std(1)
        require(np.all(sd > 0) and np.all(np.ptp(donor, axis=1) > 0), "constant normal column")
        score = ((test[None, ..., [i, 2]] - mean[:, None, None, :])/sd[:, None, None, :]).sum(-1)
        calibration = ((donor-mean[:, None])/sd[:, None]).sum(-1)
        return calibration, score, mean, sd

    z, held_z, mean, sd = combine(0)
    z20, held20, _, _ = combine(1)
    scores = dict(all28=held_z, all20=held20, m28=test[None, ..., 0], g16=test[None, ..., 2])
    gates = dict(all28=cuts(z), all20=cuts(z20), m28=cuts(m), g16=cuts(g),
                 exit28=cuts(np.where(active_g, z, -np.inf)),
                 exit_m=cuts(np.where(active_g, m, -np.inf)),
                 local28=cuts(np.where(active_h, z, -np.inf)))
    gates["fixed28"] = gates["all28"]
    flags = {}
    for arm, threshold in gates.items():
        y = scores[BASE[arm]][..., None] > threshold[:, None, None, :]
        if arm == "local28":
            y &= keep_h[..., None]
        elif arm in ("exit28", "fixed28", "exit_m"):
            y &= keep_g[..., None]
        flags[arm] = y
    metadata = dict(g16_median=medg, h16_median=medh, m_mean=mean[:, 0], m_sd=sd[:, 0],
                    g16_mean=mean[:, 1], g16_sd=sd[:, 1],
                    g16_kept=active_g.sum(1), h16_kept=active_h.sum(1))
    return flags, keep_g, keep_h, scores, gates, metadata


def record_fold(context, ids, held, donors, expected, fitted):
    flags, _, _, scores, gates, params = fitted
    record = dict(**context, n_fit=len(donors), n_held=len(held),
                  fit_sha=f.sha("\n".join(donors).encode()))
    for key, vector in params.items():
        record[key] = vector[0].item()
    for arm, prefix in (("exit28", ""), ("all28", "original_"), ("all20", "all20_"),
                        ("local28", "local_"), ("exit_m", "exit_m_"), ("m28", "m_"), ("g16", "g16_")):
        for i, t in enumerate(f.TARGETS):
            record[prefix+"t"+str(t)] = gates[arm][0, i]
    for j, index in enumerate(held):
        for arm, values in scores.items():
            key = context["policy"], context["support"], ids[index], arm
            observed = (*values[0, j], *gates[arm][0], *flags[arm][0, j].T.ravel())
            require(observed == expected.pop(key), f"F7 control disagreement {key}")
    return record


def simulate(policy, sup, pairs, x, old, prior, product, weights, expected, folds):
    """Frozen X folds never change. Rebuild batch folds for each resampled product multiset."""
    frozen = policy == "frozen"
    ids = sorted(pairs)
    donor_ids = sorted(old) if frozen else ids
    batches = np.asarray([pairs[i]["batch"] for i in ids])
    names = np.unique([p["product"] for p in pairs.values()])
    shape = (1 if frozen else len(weights), len(ids), 2)
    call_g, call_h = (np.zeros(shape, bool) for _ in range(2))
    alarms = {a:np.zeros((*shape, 2), bool) for a in ARMS if a != "random"}
    for label in np.unique(batches):
        for k, name in enumerate(names):
            held = np.flatnonzero((batches == label) & (product == k))
            require(len(held), "missing product in batch")
            if frozen:
                pool = np.flatnonzero([old[i]["product"] != name for i in donor_ids])
                require(len(pool) == 340, "missing frozen donors")
                iterator = [(np.array([0]), pool[None])]
            else:
                pool = np.flatnonzero((batches == label) & (product != k))
                require(len(np.unique(product[pool])) == 17, "missing batch donors")
                iterator = stats.repeated_donors(weights, product, k, pool)
            for idx, donors in iterator:
                train = (prior if frozen else x)[donors, 1]
                fitted = fit(train, x[held])
                flags, g, h = fitted[:3]
                where = np.ix_(idx, held)
                call_g[where], call_h[where] = g, h
                for a in alarms:
                    alarms[a][where] = flags[a]
                if idx[0] == 0:
                    require(np.array_equal(donors[0], pool), "incorrect identity draw")
                    context = dict(policy=policy, support=sup, batch=label, product=name)
                    folds.append(record_fold(context, ids, held, [donor_ids[i] for i in pool], expected, fitted))
    require(not (alarms["fixed28"] & ~alarms["exit28"]).any(), "recalibration lost a fixed-gate alarm")
    return alarms, call_g, call_h


def run(root, frozen, out, draws=4000, seed=42):
    root, frozen, out = [p.resolve() for p in (root, frozen, out)]
    require(not out.exists(), "use a new output folder")
    hashes = {}
    pairs, x, old, prior, meta = source(root, frozen, hashes)
    require(Counter(p["batch"] for p in pairs.values()) == meta["batches"], "F7 batch counts")
    expected = reference(root/"summary/geom-fuse", meta, hashes, pairs)
    checked = len(expected)
    products, product = np.unique([pairs[i]["product"] for i in sorted(pairs)], return_inverse=True)
    weights = stats.bootstrap(len(products), draws, seed)
    folds, tables = [], {}
    for policy in ("frozen", "batch"):
        streams = [simulate(policy, s, pairs, x[i], old, prior[i], product, weights, expected, folds)
                   for i,s in enumerate(stats.SUPPORTS)]
        compare(policy, pairs, x, product, weights, streams, tables)
        del streams
    require(not expected and len(folds) == 4 * len(products) * len(meta["batches"]),
            "incomplete replay")
    tables["folds"] = folds
    for file in (__file__, inc_exit_stats.__file__, f.__file__, stats.__file__, geom.__file__):
        f.read(Path(file), hashes)
    audit = dict(schema="e002-T4-v1", root=str(root), frozen=str(frozen), manifest=meta["manifest"],
                 inputs=hashes, command=shlex.join([sys.executable,"-B","-m","e002.inc_exit",*sys.argv[1:]]),
                 cwd=str(Path.cwd()), numpy=np.__version__, seed=seed, draws=draws,
                 weights_sha=f.sha(weights.tobytes()), products=products.tolist(), pairs=len(pairs),
                 batches=meta["batches"], f7_controls_checked=checked, f7_events_checked=checked*4,
                 features=FEATURES, roles=ROLES,
                 scope="Exploratory Y score replay. No generated answers changed or speed measured.",
                 protocol="Same support, other 17 products' normals. Frozen X original cut primary, batch refitted "
                          "separately. Carry g16 >= median, else No. Population z scores on all normal donors. "
                          "Strict greater than descending zero-based floor(n*target/100) with skipped normals "
                          "at minus infinity. Fixed28 uses unmodified full-calibration cuts.")
    write_summary(out, tables, audit)
    print(out, checked, "F7 pair-level controls matched,", draws, "paired bootstrap draws")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "frozen", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    run(**vars(parser.parse_args()))
