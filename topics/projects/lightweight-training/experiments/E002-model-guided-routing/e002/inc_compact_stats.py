"""M8. Score one accepted X or Y cohort. All comparisons are within support."""
import argparse
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_regrid_stats as grid
from .config import digest
from .inc_account import table
from .inc_fuse import read, require, sha
from .inc_guard_band import Y_MANIFEST
from .runlog import write_json

MODES = ("a", "b", "c", "i")
CONTRASTS = (("c", "b"), ("c", "i"))
LIMITS = dict(grid.LIMITS, N_type=-.02, N_location=-.02)
SIZES = {grid.X_MANIFEST: 360, Y_MANIFEST: 720}


def check_answers(z, questions, role, side):
    for kind in ("binary", "type", "location"):
        q = questions.get((z["pair_id"], role, kind))
        tag = side.upper()+"_"+kind
        require((q is not None) == bool(z[tag]), "question mask")
        if q:
            require(z[tag+"_truth"] == q["truth_letter"] and
                    int(z[tag]) == (z[tag+"_pred"] == q["truth_letter"]), "answer mismatch")
        if kind == "location":
            z["answer_"+side] = q["menu"].get(z[tag+"_pred"], "invalid") if q else ""
            require(z[side.upper()+"_joint"] == (str(int(z[tag])*int(z[side.upper()+"_type"])) if q else ""),
                    "joint mask or outcome")
            return q["truth_semantic"] if q else ""


def load(root, *, study="compact", modes=MODES):
    hashes = {}
    src, folder = root/"dataset/data", root/"summary"/study
    pairs, _, manifest = grid.fuse.cohort(src, hashes)
    meta = grid.audit.load(folder/"audit.json", hashes)
    require(meta["manifest"] == manifest and meta["n"] == len(pairs) == SIZES.get(manifest)
            and Path(meta["root"]) == root and "cases.csv" in meta["sha"], study+" cohort")
    raw = read(src/"questions.jsonl", hashes)
    lock = dict(line.split()[::-1] for line in read(src/"MANIFEST.sha256", hashes).decode().splitlines())
    require(sha(raw) == lock["questions.jsonl"], "question digest")
    questions = {(q["pair_id"], q["role"], q["kind"]): q for q in map(json.loads, raw.splitlines())}
    data, old = grid.controls(root, pairs, manifest, hashes)
    seen = set()
    for z in grid.audit.rows(folder, manifest, hashes):
        arm, i, s, m = (z[k] for k in ("arm", "pair_id", "support", "mode"))
        require(s in grid.SUPPORTS and m in modes and arm == grid.name(s, m) and
                i in pairs and (arm, i) not in seen, f"duplicate or unknown {study} case")
        seen.add((arm, i))
        if m == "a":
            require(all(z[k] == v for k, v in data[arm][i].items()), "original changed")
        data[arm][i] = z
    require(len(seen) == len(pairs)*len(modes)*len(grid.SUPPORTS), f"incomplete {study} coverage")
    for arm, cases in data.items():
        for i, z in cases.items():
            v, n = float(z["v"]), float(z["n"])
            require(all(z[k] == pairs[i][k] for k in grid.IDENTITY) and v-n == float(z["D"]) and
                    (v+n)/2 == float(z["C"]), "case mismatch")
            for role, side in grid.audit.SIDES.items():
                location = check_answers(z, questions, role, side)
                if (arm, i) in seen:
                    a = data[grid.name(z["support"], "a")][i]
                    cells = json.loads(z["cells_"+side])
                    require(z["location_"+side] == location and z["vote_"+side] in grid.QUADRANTS
                            and len(set(cells)) == len(cells) == 12 and json.loads(z["anchors_"+side]) == cells
                            and (study == "pairgrid" or all(z[k+side] == a[k+side] for k in ("vote_", "cells_", "g_"))),
                            "changed geometry or location")
            if (arm, i) in seen:
                z["vote"] = int(z["vote_v"] == z["location_v"]) if z["location_v"] else ""
    return hashes, manifest, data, old


def fixed_intervals(data, s, draws, *, modes=MODES, contrasts=CONTRASTS):
    """Each draw fits only a's normal margins and applies those cuts to every arm."""
    base = data[grid.name(s, "a")]
    ids = sorted(base)
    _, g = np.unique([base[i]["product"] for i in ids], return_inverse=True)
    batch = np.array([base[i]["batch"] for i in ids])
    tiny = np.array([base[i]["bin"] == "tiny" for i in ids])
    w = grid.stats.bootstrap(len(np.unique(g)), draws, grid.SEED)
    rates = {}
    for m in modes:
        cases = data[grid.name(s, m)]
        v, n = (np.array([float(cases[i][k]) for i in ids]) for k in ("v", "n"))
        if m == "a":
            cuts = grid.camera.thresholds(n, g, batch, w)
        rates[m], _ = grid.camera.gates(n, v, g, batch, w, cuts)
        small, _ = grid.camera.gates(n[tiny], v[tiny], g[tiny], batch[tiny], w, cuts)
        for t in grid.TARGETS:
            rates[m]["tiny_hit"+str(t)] = small["hit"+str(t)]
    for m, r in grid.comparisons(modes, contrasts):
        if r in grid.CONTROLS:
            continue
        for key, x in rates[m].items():
            diff = x-rates[r][key] if r else x
            lo, hi = np.nanquantile(diff[1:], (.025, .975))
            yield dict(support=s, mode=m, arm=grid.name(s, m), reference=grid.name(s, r) if r else "",
                       metric="fixed_"+key, n=int(tiny.sum()) if key.startswith("tiny") else len(ids),
                       value=x[0], contrast=diff[0], lo=lo, hi=hi, draws=int(np.isfinite(diff[1:]).sum()))


def summarize(data, old, draws=grid.DRAWS, *, modes=MODES, contrasts=CONTRASTS):
    out = grid.summarize(data, old, [], draws, grids=modes, contrasts=contrasts)
    del out["cost"]
    for s in grid.SUPPORTS:
        out["paired"].extend(fixed_intervals(data, s, draws, modes=modes, contrasts=contrasts))
    for z in out["paired"]:
        if (z["metric"] in ("N_type", "N_location") and z["mode"] in modes[1:]
                and z["reference"] == grid.name(z["support"], "a")):
            limit = LIMITS[z["metric"]]
            out["decision"].append(dict(z, ref_value=z["value"]-z["contrast"], limit=limit, relation=">=",
                passed=int(z["contrast"] >= limit-1e-12), interval_passed=int(z["lo"] >= limit-1e-12)))
    for s in grid.SUPPORTS:
        for m in modes[1:]:
            checks = [z for z in out["decision"] if z["mode"] == m and z["support"] == s]
            require(len(checks) == len(LIMITS) and {z["metric"] for z in checks} == LIMITS.keys(),
                    "missing endpoint")
    return out


def run(root, out):
    require(__debug__ and not out.exists() and out.parent == root/"summary", "new private destination")
    hashes, manifest, data, old = load(root)
    records = summarize(data, old)
    passed = {m: all(z["passed"] for z in records["decision"] if z["mode"] == m) for m in MODES[1:]}
    out.mkdir()
    for stem, rows in records.items():
        table(out/(stem+".csv"), rows)
    write_json(out/"audit.json", dict(command=shlex.join(sys.orig_argv), manifest=manifest, n=SIZES[manifest],
        inputs=hashes, sha={f.name:digest(f) for f in sorted(out.glob("*.csv"))},
        modules={str(p):digest(p) for p in (__file__, grid.__file__, grid.stats.__file__,
                 grid.camera.__file__, grid.audit.__file__, grid.geom.__file__, grid.fuse.__file__)},
        draws=grid.DRAWS, seed=grid.SEED, contrasts=CONTRASTS, point_criteria_both_supports=passed,
        preferred="i" if passed["i"] else "c" if passed["c"] else None,
        primary="Eight point criteria vs a on each support. Intervals flag risk separately. Rates are fractions.",
        calibration="Native m, strict >. By batch, leave out one product, fit the other 17 products' normals. "
                    "Tiny uses these same cuts. Batch refits each arm, fixed applies a's cuts to all M8 arms. "
                    "Paired 95% product bootstrap refits donor cuts on each draw. Unprefixed hit10/fp10 and "
                    "hit5/fp5 pool batches. hits/fp are first-token Yes. within_auc combines batches per product.",
        changes="Main and flips compare to a. Details and strata also compare c to b and i at batch m 10%. "
                "Added fp is a new false alarm. N_binary records correct No. Absent locations are excluded."))
    print(out, {k:len(v) for k,v in records.items()}, passed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.root.resolve(strict=True), args.out.resolve())
