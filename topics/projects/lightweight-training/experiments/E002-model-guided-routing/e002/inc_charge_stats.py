"""L10. Transfer of the donor effect between raw and comparison rows.

All contrasts are interventions on the first image. No task score or
cross-model margin comparison is defined for these layouts.
"""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
from math import lcm
from pathlib import Path
import shlex
import sys

import numpy as np

from .config import NO, YES, digest
from .inc_account import table
from .inc_fuse import require
from .inc_stats import bootstrap
from .runlog import write_json

SEED, DRAWS = 42, 4000
CELLS = {"paired": ("00", "01", "10", "11"),
         **{k: ("00", "11") for k in ("ad", "full", "global", "all28")}}
ROLES = {"V": "visible", "N": "normal"}
READINGS = {"yes": "invalid", "strict": "strict_invalid", "period": "period_invalid",
            "library": "library_invalid"}
FLAGS = (*READINGS, *READINGS.values(), "tie", "changed_tie")
METRICS = ("m", *READINGS)
SUBSETS = ("no_qs", "no_overlap", "area_reverse", "time_reverse", "strength_reverse")


def layout(trials, blocks):
    """Infer expected (receiver, donor) metadata from the independent code blocks."""
    by_camera, donor, receiver = defaultdict(set), {}, {}
    keys = set()
    for z in blocks:
        p, c, a, b = (str(z[k]) for k in ("product", "camera", "a", "b"))
        key = p, c, a, b
        require(a < b and key not in keys and all(z[k] in (True, False) for k in SUBSETS)
                and z["no_qs"] == ("QS" not in (a, b)), "code block")
        keys.add(key)
        for side in ("a", "b"):
            code = str(z[side])
            by_camera[p, c].add(code)
            for name, mapping in (("d", donor), ("r", receiver)):
                pid = z[name+side]
                require(mapping.setdefault((p, c, code), pid) == pid, "inconsistent roles")
    products = Counter(p for p, c in by_camera)
    require(len(products) == 18 and set(products.values()) == {5}
            and all(2 <= len(s) <= 4 for s in by_camera.values())
            and len(keys) == 274 and keys == {(p, c, a, b) for (p, c), codes in by_camera.items()
                                               for a, b in combinations(sorted(codes), 2)}, "block coverage")
    require(len(donor) == len(receiver) == 265 and len(set(donor.values()) | set(receiver.values())) == 530,
            "donor or receiver reuse")
    design = {(rid, donor[p, c, d]): (p, c, code, d) for (p, c, code), rid in receiver.items()
              for d in sorted(by_camera[p, c])}
    require(len(design) == 813 and trials.keys() == set(receiver.values())
            and sum(map(len, trials.values())) == len(design)
            and {(r, d) for r in trials for d in trials[r]} == design.keys(), "trial coverage")
    return design


def reading(z):
    flags = {k: int(z[k]) for k in FLAGS}
    first, lib = int(z["first_token"]), int(z["library_token"])
    require(set(flags.values()) <= {0, 1} and all(flags[k]+flags[v] <= 1 for k, v in READINGS.items())
            and first >= 0 and lib >= 0 and flags["yes"] == (first == YES)
            and flags["invalid"] == (first not in (YES, NO)) and flags["library"] == (lib == YES)
            and flags["library_invalid"] == (lib not in (YES, NO))
            and flags["changed_tie"] == (first != lib) and flags["changed_tie"] <= flags["tie"],
            "answer or tie flags")
    m = float(z["m"])
    require(np.isfinite(m) and (not flags["tie"] or first == (YES if m >= 0 else NO)), "margin")
    if z["g16"]:
        require(z["route"] in ("full", "global", "all28") and np.isfinite(float(z["g16"])), "Qwen score")
    return dict(m=m, **flags, first_token=first, library_token=lib)


def load(root, design, manifest):
    folder = root/"summary/charge"
    audit, source = folder/"audit.json", folder/"cases.csv"
    hashes = {str(f): digest(f) for f in (audit, source)}
    meta = json.loads(audit.read_bytes())
    require(meta["manifest"] == manifest and meta["source"] == str(root/"dataset")
            and meta["n"] == 265 and meta["sha"][source.name] == hashes[str(source)], "case provenance")
    rows, bins = {}, {}
    with source.open(newline="") as f:
        for z in csv.DictReader(f):
            r, d = z["pair_id"], z["donor_id"]
            route, cell, role = z["route"], z["cell"], z["role"]
            key = r, d, route, cell, role
            require(key not in rows and route in CELLS and cell in CELLS[route] and role in ROLES.values()
                    and design.get((r, d)) == tuple(z[k] for k in ("product", "camera", "code", "donor_code"))
                    and bins.setdefault(r, z["bin"]) == z["bin"], "case key or metadata")
            rows[key] = reading(z)
    require(len(rows) == 19512 == len(design)*len(ROLES)*sum(map(len, CELLS.values())), "case coverage")
    return rows, hashes


def effects(x):
    total = x["11"] - x["00"]
    if len(x) == 2:
        return dict(total=total)
    cmp_E, cmp_D = x["01"] - x["00"], x["11"] - x["10"]
    raw_E, raw_D = x["10"] - x["00"], x["11"] - x["01"]
    cmp, raw = (cmp_E + cmp_D)/2, (raw_E + raw_D)/2
    require(np.allclose(cmp + raw, total, atol=1e-12, rtol=0)
            and np.allclose(cmp_D - cmp_E, raw_D - raw_E, atol=1e-12, rtol=0), "factor decomposition")
    return dict(total=total, cmp=cmp, raw=raw, interaction=cmp_D-cmp_E,
                cmp_E=cmp_E, cmp_D=cmp_D, raw_E=raw_E, raw_D=raw_D,
                cmp_minus_half=cmp-total/2, raw_minus_half=raw-total/2, cmp_minus_raw=cmp-raw)


def crossover(values, blocks, pos):
    """Each donor and each receiver occurs once on either side of the contrast."""
    def take(r, d):
        return values[[pos[z["r"+r], z["d"+d]] for z in blocks]]
    return ((take("a", "a") - take("a", "b")) + (take("b", "b") - take("b", "a")))/2


def aggregate(labels, values, keep):
    """Equal units per camera, cameras per product, products per estimate.

    Input is observations x contrasts. Draw jointly across all columns.
    """
    sizes = Counter(labels[i] for i in np.flatnonzero(keep))
    cameras = Counter(p for p, c in sizes)
    names = sorted(cameras)
    n = int(keep.sum())
    eligible = len(names) >= 10 and len(sizes) >= 30
    counts = dict(n=n, cameras=len(sizes), products=len(names), draws=DRAWS if eligible else 0)
    # Delay division so cancellation of fractional weights cannot
    # turn a zero Yes contrast into a directional finding.
    denominator = lcm(*(cameras[p]*count for (p, c), count in sizes.items()))
    weights = np.zeros((len(names), len(labels)))
    for i in np.flatnonzero(keep):
        p, c = labels[i]
        weights[names.index(p), i] = denominator//(cameras[p]*sizes[p, c])
    require((weights.sum(1) == denominator).all() and np.isfinite(values).all(), "hierarchical means")
    totals = weights @ values
    summary = [dict(counts, estimate="", lo="", hi="", direction="") for _ in range(values.shape[1])]
    if n:
        for row, x in zip(summary, totals.mean(0)/denominator, strict=True):
            row["estimate"] = x
    if eligible:
        samples = bootstrap(len(names), DRAWS, SEED)[1:] @ totals / (len(names)*denominator)
        bounds = np.quantile(samples, (.025, .975), axis=0)
        for row, (lo, hi) in zip(summary, bounds.T, strict=True):
            row.update(lo=lo, hi=hi, direction=int(lo > 0)-int(hi < 0))
    products = {p: dict(n=sum(v for (q, c), v in sizes.items() if p == q), cameras=cameras[p],
                        estimates=x) for p, x in zip(names, totals/denominator, strict=True)}
    return summary, products


def decision(main, secondary):
    rows = []
    by = {(z["effect"], z["metric"]): z for z in main if z["route"] == "paired" and z["axis"] == "Dsc"}
    for k in ("cmp", "raw"):
        checks = dict(total_hi=by["total", "m"]["hi"], term_hi=by[k, "m"]["hi"],
                      at_E=by[k+"_E", "m"]["estimate"], at_D=by[k+"_D", "m"]["estimate"],
                      yes=by[k, "yes"]["estimate"], versus_half_hi=by[k+"_minus_half", "m"]["hi"])
        rows.append(dict(test="primary", subset="all", term=k, **checks,
                         dominates=int(all(v < 0 for v in checks.values()))))
    require(sum(r["dominates"] for r in rows) <= 1, "contradictory primary decision")
    for tag in ("all", *SUBSETS):
        estimates = {z["effect"]: z for z in secondary if z["subset"] == tag and z["route"] == "paired"
                     and z["metric"] == "m" and z["axis"] == "Dsc"}
        direct = estimates["cmp_minus_raw"]
        for k, sign in (("cmp", 1), ("raw", -1)):
            own = estimates[k]["direction"]
            diff = sign*direct["direction"] if direct["draws"] else ""
            rows.append(dict(test="association", subset=tag, term=k, n=direct["n"],
                             cameras=direct["cameras"], products=direct["products"],
                             term_direction=own, versus_other_direction=diff,
                             supported_direction=own if own == diff else 0))
    return rows


def flips(left, right):
    """Counts over matched donor-receiver trials. Invalid is its own response."""
    counts = {}
    for metric, bad in READINGS.items():
        up = int((right[metric] > left[metric]).sum())
        down = int((right[metric] < left[metric]).sum())
        net = int(right[metric].sum()-left[metric].sum())
        require(net == up-down, "Yes net")
        counts.update({metric+"_up": up, metric+"_down": down, metric+"_net": net,
                       bad+"_in": int((right[bad] > left[bad]).sum()),
                       bad+"_out": int((right[bad] < left[bad]).sum())})
    for token in ("first_token", "library_token"):
        changed = left[token] != right[token]
        tied = (left["tie"] + right["tie"]) > 0
        counts[token+"_changes"] = int(changed.sum())
        counts[token+"_changes_with_tie"] = int((tied & changed).sum())
    return counts


def summarize(rows, design, blocks):
    trials = sorted(design)
    labels = [design[k][:2] for k in trials]
    result = defaultdict(list)
    values = {}
    for route, cells in CELLS.items():
        for cell in cells:
            for axis, role in ROLES.items():
                items = [rows[r, d, route, cell, role] for r, d in trials]
                x = {k: np.array([z[k] for z in items]) for k in items[0]}
                values[route, cell, axis] = x
                result["answers"].append(dict(route=route, cell=cell, axis=axis, n=len(items),
                    raw_mean_m=x["m"].mean(), **{k: int(x[k].sum()) for k in FLAGS}))
    edges = [(r, "00", r, "11") for r in CELLS]
    edges += [("paired", a, "paired", b) for a, b in
              (("00", "01"), ("10", "11"), ("00", "10"), ("01", "11"))]
    edges += [("paired", c, "ad", c) for c in CELLS["ad"]]
    for r, a, s, b in edges:
        for axis in ROLES:
            result["flips"].append(dict(source=r, start=a, target=s, end=b, axis=axis, n=len(trials),
                                        **flips(values[r, a, axis], values[s, b, axis])))

    contrasts = {}
    for metric in METRICS:
        for axis in ("Dsc", "C", "V", "N"):
            if metric not in ("m", "yes") and axis != "Dsc":
                continue
            for route, cells in CELLS.items():
                x = {}
                for cell in cells:
                    v, n = (values[route, cell, role][metric] for role in ROLES)
                    x[cell] = {"Dsc": v-n, "C": (v+n)/2, "V": v, "N": n}[axis]
                for effect, array in effects(x).items():
                    contrasts[route, effect, metric, axis] = array
            contrasts["paired-ad", "total", metric, axis] = (
                contrasts["paired", "total", metric, axis] - contrasts["ad", "total", metric, axis])
    estimates, products = aggregate(labels, np.column_stack(list(contrasts.values())), np.ones(len(labels), bool))
    for key, estimate in zip(contrasts, estimates, strict=True):
        route, effect, metric, axis = key
        result["main"].append(dict(route=route, effect=effect, metric=metric, axis=axis, **estimate))
    for name, group in products.items():
        cols = {"_".join(k): v for k, v in zip(contrasts, group["estimates"], strict=True)
                if k[2] in ("m", "yes") and k[3] == "Dsc"}
        result["product"].append(dict(product=name, n=group["n"], cameras=group["cameras"], **cols))

    selected = [k for k in contrasts if k[0] in CELLS and k[1] in ("total", "raw", "cmp", "cmp_minus_raw")
                and k[2] in ("m", "yes") and k[3] == "Dsc"]
    cross = crossover(np.column_stack([contrasts[k] for k in selected]), blocks,
                      {k: i for i, k in enumerate(trials)})
    cameras = [(z["product"], z["camera"]) for z in blocks]
    for tag in ("all", *SUBSETS):
        keep = np.array([tag == "all" or z[tag] for z in blocks], dtype=bool)
        estimates, _ = aggregate(cameras, cross, keep)
        for key, estimate in zip(selected, estimates, strict=True):
            route, effect, metric, axis = key
            result["blocks"].append(dict(subset=tag, route=route, effect=effect, metric=metric,
                                         axis=axis, **estimate))
    result["decision"] = decision(result["main"], result["blocks"])
    return result


def run(root, out):
    from . import inc_charge_design as design
    require(not out.exists() and out.parent == root/"summary", "new private destination")
    trials, _, blocks = design.index(root)
    index = layout(trials, blocks)
    rows, hashes = load(root, index, design.MANIFEST)
    allocation = root/"summary/charge-design/audit.json"
    hashes[str(allocation)] = digest(allocation)
    result = summarize(rows, index, blocks)
    out.mkdir()
    for key, records in result.items():
        table(out/(key+".csv"), records)
    primary = [z["term"] for z in result["decision"] if z.get("dominates")]
    audit = dict(command=shlex.join(sys.orig_argv), inputs=hashes, module=digest(__file__),
        design=digest(design.__file__), manifest=design.MANIFEST, source=str(root/"dataset"),
        n=len(trials), trials=len(index), blocks=len(blocks), cases=len(rows), seed=SEED, draws=DRAWS,
        primary=primary[0] if primary else "unresolved", sha={f.name: digest(f) for f in sorted(out.glob("*.csv"))},
        convention="00 E, 11 D. First bit raw, second comparison. cmp_E and cmp_D hold raw fixed. "
                   "raw_E and raw_D hold comparison fixed. Dsc=V-N, C=(V+N)/2. Yes fractions include invalid "
                   "in denominator. Flips count changes into and out of Yes, including invalid transitions. "
                   "Answers and flips use raw trial counts. Main and blocks give equal weight per trial or "
                   "code pair within camera, per camera within product, then per represented product. "
                   "Blocks=(AA+BB-AB-BA)/2. Paired product percentile 95% intervals omitted below 10 products "
                   "or 30 cameras. Association requires same nonzero direction for term and term minus other. "
                   "Diagnostic responses only, no deployment or semantic inference.")
    write_json(out/"audit.json", audit)
    print(out, {k: len(v) for k, v in result.items()}, audit["primary"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.root.resolve(strict=True), args.out.resolve())
