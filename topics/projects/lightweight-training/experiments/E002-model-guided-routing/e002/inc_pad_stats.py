"""S7/S8 quality gates, tiny subset with the full calibration population, and signed changes."""
import argparse
from collections import defaultdict, Counter
import csv
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_camera_stats as camera, inc_stats as stats
from .config import digest
from .inc_account import table
from .inc_crop_check import name
from .inc_fuse import require
from .runlog import write_json

RULES = {"batch_hit10": (">", -.02), "within_auc": (">", -.01),
         "V_type": (">=", -.02), "V_location": (">=", -.02),
         "N_type": (">=", -.02), "N_location": (">=", -.02)}
ROUTE = "core12.pool"
SEED, DRAWS = 42, 4000


def criterion(key, value):
    op, bound = RULES[key]
    return value > bound+1.e-12 if op == ">" else value >= bound-1.e-12


def paired_counts(a, b):
    """Treatment, reference with identical missingness."""
    a, b = np.array(a, float), np.array(b, float)
    require(np.array_equal(np.isfinite(a), np.isfinite(b)), "endpoint missingness")
    use = np.isfinite(a)
    a, b = a[use], b[use]
    require(np.isin(a, [0, 1]).all() and np.isin(b, [0, 1]).all(), "non-binary endpoint")
    return dict(n=int(use.sum()), current=int(a.sum()), original=int(b.sum()),
                added=int((a>b).sum()), lost=int((a<b).sum()))


def run(root, out):
    folder = root/"summary/pad"
    anchor = folder/"audit.json"
    proof = {str(anchor): digest(anchor)}
    meta = json.loads(anchor.read_bytes())
    require(meta["draws"] == DRAWS and meta["seed"] == SEED, "calibration provenance")
    def load(stem):
        file = folder/(stem+".csv")
        proof[str(file)] = digest(file)
        require(proof[str(file)] == meta["sha"][file.name], "changed "+stem)
        with file.open() as stream:
            return list(csv.DictReader(stream))
    groups, order = defaultdict(dict), defaultdict(dict)
    audit = {(z["support"], z["stage"]): z for z in load("drift")}
    for z in load("cases"):
        arm = z["arm"]
        require(z["pair_id"] not in groups[arm], "duplicate case")
        groups[arm][z["pair_id"]] = z
    for z in load("decisions"):
        if z["target"] == "10" and z["method"] == "m" and z["policy"] == "batch":
            arm = z["arm"]
            require(z["pair_id"] not in order[arm], "duplicate decision")
            order[arm][z["pair_id"]] = z
    paired = {(z["arm"], z["metric"]): z for z in load("paired") if z["reference"]}
    ids = sorted(groups[ROUTE])
    n = len(ids)
    require(n == meta["n"] and n in (360,720,1080) and len(groups) == len(order) == 8, "cohort size")
    first = [groups[ROUTE][i] for i in ids]
    labels, g = np.unique([z["product"] for z in first], return_inverse=True)
    batch = np.array([z["batch"] for z in first])
    tiny = np.array([z["bin"] == "tiny" for z in first])
    require(len(labels) == 18 and set(Counter(zip(g,batch)).values()) == {10}, "product/batch")
    weights = stats.bootstrap(len(labels), DRAWS, SEED)
    outputs = defaultdict(list)
    for s in ("R1", "R2"):
        base = name(s, ROUTE, "original")
        exact = all(int(audit[s, k]["any"]) == 0 and int(audit[s,k]["n"]) == 2*n for k in ("control","h31"))
        key = lambda a: [groups[a][p] for p in ids]
        for mode in ("original", "control", "sparse", "support"):
            a = name(s, ROUTE, mode)
            require(set(ids) == groups[a].keys() == order[a].keys(), "incomplete "+a)
            rows = key(a)
            require(all(z[k]==old[k] for z,old in zip(rows,first,strict=True)
                        for k in ("pair_id","batch","camera","product","bin","code")), "mismatched identities")
            v, norm = (np.array([float(z[k]) for z in rows]) for k in ("v","n"))
            primary = {k: np.array([int(order[a][p][k]) for p in ids]) for k in ("hit","fp")}
            for k in ("V_type","N_type","V_location","N_location","V_joint","N_joint"):
                primary[k] = np.array([float(z[k]) if z[k] != "" else np.nan for z in rows])
            limits = camera.thresholds(norm, g, batch, weights)
            rates, flags = camera.gates(norm[tiny],v[tiny],g[tiny],batch[tiny],weights,limits)
            require(np.array_equal(flags["hit10"],primary["hit"][tiny]), "tiny score vs full calibration")
            if mode == "original":
                ref, r_tiny = primary, rates["hit10"]
                continue
            if mode == "control" and exact:
                require(all(np.array_equal(primary[k],ref[k],equal_nan=True) for k in primary), "original changed")
            head = dict(support=s, mode=mode, arm=a, reference=base)
            d = rates["hit10"]-r_tiny
            lo, hi = np.nanquantile(d[1:], [.025, .975])
            cnt = paired_counts(primary["hit"][tiny], ref["hit"][tiny])
            require(np.isclose(d[0], (cnt["added"]-cnt["lost"])/cnt["n"]), "tiny rates")
            outputs["tiny"].append(dict(head, **cnt, contrast=d[0], lo=lo, hi=hi,
                                       draws=int(np.isfinite(d[1:]).sum())))
            for k,(op, limit) in RULES.items():
                z = paired[a,k]
                require(z["reference"] == base, "wrong reference")
                outputs["decision"].append(dict(head,metric=k,exact=int(exact),n=z["n"],value=z["value"],
                  contrast=z["contrast"],lo=z["lo"],hi=z["hi"],relation=op,bound=limit,
                  passed=int(criterion(k,float(z["contrast"]))),interval_passed=int(criterion(k,float(z["lo"])))))
            for j,label in enumerate(labels):
                keep = g == j
                totals = {}
                for k in primary:
                    totals.update({k+"_"+key:val for key,val in paired_counts(primary[k][keep],ref[k][keep]).items()})
                outputs["products"].append(dict(head, product=label, **totals))
    out.mkdir(exist_ok=False, parents=True)
    for k, rows in outputs.items():
        table(out/(k+".csv"),rows)
    passed = {mode:all(t["passed"] and t["exact"] for t in outputs["decision"] if t["mode"]==mode)
              for mode in ("control","support","sparse")}
    require(len(outputs["decision"]) == 6*len(RULES), "missing decision")
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),inputs=proof,script=digest(__file__),
      seed=SEED,draws=DRAWS,manifest=meta["manifest"],passed=passed,sha={f.name:digest(f) for f in sorted(out.glob("*.csv"))}))
    print(root.name,n,passed)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.root.resolve(strict=True),args.out.resolve())
