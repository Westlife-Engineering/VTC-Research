"""A10. Paired score decompositions on Y, using whole products as clusters.

Rows indexed by mask use identical physical sites for all source combinations.
The first letter supplies the 12 core rows. The second supplies the remaining
564. Lowercase v,n use the same 12 sites without any periphery. Only each
image's own short selection and the unmodified dense images are A8 endpoints.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_corner_strata, inc_stats
from .config import digest
from .inc_account import table
from .runlog import write_json


SUPPORTS = ("R1", "R2")
REFERENCES = ("pool", "full")
MASKS = ("V", "N", "B")
MODES = ("VV", "VN", "NV", "NN", "VT", "TV", "NT", "TN", "TT", "v", "n")
DRAWS, SEED = 4000, 42
# All signs below express an increase from N to V, including the amount
# removed by deletion. The paired answer table uses actual before -> after.
CONTRASTS = {
    "K_insert": ("VN", "NN"), "K_removed": ("VV", "NV"),
    "O_insert": ("NV", "NN"), "O_removed": ("VV", "VN"),
    "K_on_T": ("VT", "NT"), "O_on_T": ("TV", "TN"),
    "T_core_on_N": ("TN", "NN"), "N_core_on_T": ("NT", "TT"),
    "T_outer_on_N": ("NT", "NN"), "N_outer_on_T": ("TN", "TT"),
    "D": ("VV", "NN"), "D_S": ("v", "n"),
}
FLIP_PATHS = (
    ("NN", "VN"), ("VV", "NV"), ("NN", "NV"), ("VV", "VN"),
    ("NT", "VT"), ("TN", "TV"), ("NN", "TN"), ("TT", "NT"),
    ("NN", "NT"), ("TT", "TN"), ("VV", "VT"), ("VV", "TV"),
    ("v", "VV"), ("n", "NN"),
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def same(a, b, name):
    require(np.allclose(a, b, atol=1e-12, rtol=0), "identity failed: "+name)


def decompose(m, own_v, own_n):
    """Linear in m, so the identities hold per pair and for every paired draw."""
    x = {key: m[left]-m[right] for key, (left, right) in CONTRASTS.items()}
    x["K"] = (x["K_insert"] + x["K_removed"])/2
    x["O"] = (x["O_insert"] + x["O_removed"])/2
    x["D_self"] = own_v-own_n
    x["K_minus_D_S"] = x["K"]-x["D_S"]
    x["D_S_minus_D_self"] = x["D_S"]-x["D_self"]
    x["A8_D"] = x["D"]-x["D_self"]
    x["C"] = (m["VV"]+m["NN"])/2
    x["C_S"] = (m["v"]+m["n"])/2
    x["C_self"] = (own_v+own_n)/2
    x["A8_C"] = x["C"]-x["C_self"]
    x["joint_VN"] = m["VV"]+m["NN"]-m["VN"]-m["NV"]
    x["joint_NT"] = m["NN"]+m["TT"]-m["NT"]-m["TN"]
    x["joint_net"] = x["joint_VN"]-x["joint_NT"]
    same(x["K"]+x["O"], x["D"], "K + O")
    same(x["K_minus_D_S"]+x["O"]+x["D_S_minus_D_self"], x["A8_D"], "A8")
    same(x["K_removed"]-x["K_insert"], x["joint_VN"], "core interaction")
    same(x["O_removed"]-x["O_insert"], x["joint_VN"], "outer interaction")
    same(-x["T_core_on_N"]-x["N_core_on_T"], x["joint_NT"], "normal seam")
    return x


def subtract(a, b):
    return {key: a[key]-b[key] for key in a}


def effects(scores):
    """scores[reference, mask][mode] is a vector in canonical pair order."""
    out = {}
    for ref in REFERENCES:
        v, n = scores[ref, "V"]["v"], scores[ref, "N"]["n"]
        for mask in MASKS:
            out[ref, mask] = decompose(scores[ref, mask], v, n)
    for mask in MASKS:
        out["delta", mask] = subtract(out["full", mask], out["pool", mask])
        check = decompose(subtract(scores["full", mask], scores["pool", mask]),
                          scores["full", "V"]["v"]-scores["pool", "V"]["v"],
                          scores["full", "N"]["n"]-scores["pool", "N"]["n"])
        for key in check:
            same(out["delta", mask][key], check[key], "delta "+key)
    for ref in (*REFERENCES, "delta"):
        for mask in ("V", "N"):
            x = subtract(out[ref, mask], out[ref, "B"])
            same(x["K"], -x["O"], "shared dense endpoints")
            # O is the negative of K in these contrasts. Avoid duplicating it.
            out[ref, mask+"-B"] = {k: x[k] for k in (
                "K", "K_insert", "K_removed", "K_on_T", "O_on_T", "D_S",
                "K_minus_D_S", "joint_VN", "joint_NT", "joint_net")}
    return out


def cycles(ids, base):
    groups = defaultdict(list)
    for pid in ids:
        groups[base[pid]["product"], base[pid]["camera"]].append(pid)
    out = {}
    for group in groups.values():
        require(len(group) >= 3, "donor and blind need distinct pairs")
        group.sort()
        for j, pid in enumerate(group):
            out[pid] = (group[(j+1) % len(group)], group[j-1])
    return out


def parse(rows, ids, batches, a8):
    """Build fixed-length arrays, checking every source key before aggregation."""
    index = {pid: j for j, pid in enumerate(ids)}
    base = a8["core12.pool"]
    peers = cycles(ids, base)
    shape = len(ids)
    data = {(s, r, a, mode): (np.full(shape, np.nan), np.full(shape, "", dtype="U7"))
            for s in SUPPORTS for r in REFERENCES for a in MASKS for mode in MODES}
    geometry = {}
    for row in rows:
        s, ref, mask, mode, pid = (row[k] for k in ("support", "reference", "mask", "mode", "pair_id"))
        key = s, ref, mask, mode
        require(key in data and pid in index, f"unexpected key {key} {pid}")
        j = index[pid]
        scores, pred = data[key]
        require(not pred[j], f"duplicate {key} {pid}")
        require(row["batch"] == batches[j] and all(row[k] == base[pid][k]
                for k in ("product", "camera", "bin", "code")), "pair metadata "+pid)
        require((row["donor_id"], row["blind_id"]) == peers[pid], "donor cycle "+pid)
        core = json.loads(row["core"])
        require(isinstance(core, list) and len(core) == 12 and
                all(type(i) is int and 0 <= i < 576 for i in core) and len(set(core)) == 12,
                "invalid core "+pid)
        cov = float(row["coverage"])
        require(0 <= cov <= 1+1e-12, "invalid coverage "+pid)
        layout = tuple(core), cov
        require(geometry.setdefault((s, mask, pid), layout) == layout, "changed layout "+pid)
        call = row["pred"]
        require(call in ("Yes", "No", "invalid") and row["valid"] == str(int(call != "invalid")),
                "invalid answer encoding "+pid)
        scores[j], pred[j] = float(row["m"]), call
    for key, (m, _) in data.items():
        require(np.isfinite(m).all(), f"missing or non-finite {key}")
    for s, suffix in zip(SUPPORTS, ("", ".r2")):
        for j, pid in enumerate(ids):
            donor, blind = peers[pid]
            require(geometry[s, "B", pid][0] == geometry[s, "V", blind][0], "blind core "+pid)
            for ref in REFERENCES:
                full, short = (a8[a+"."+ref+suffix] for a in ("full", "core12"))
                same(geometry[s, "V", pid][1], float(short[pid]["coverage"]), "A8 coverage")
                for mask in MASKS:
                    for mode, old, role in (("VV", full[pid], "V"), ("NN", full[pid], "N"),
                                            ("TT", full[donor], "N"), ("v", short[pid], "V"),
                                            ("n", short[pid], "N")):
                        if mode.islower() and mask != role:
                            continue
                        m, pred = data[s, ref, mask, mode]
                        require(m[j] == float(old[role.lower()]) and pred[j] == old[role+"_binary_pred"],
                                f"A8 mismatch {s} {ref} {mask} {mode} {pid}")
    return data, geometry


def read(root):
    folder = root/"summary/carrier"
    audit, cases = folder/"audit.json", folder/"cases.csv"
    meta = json.loads(audit.read_bytes())
    require(meta.get("passed", True) and digest(cases) == meta["sha"]["cases.csv"], "carrier audit")
    a8, ids, products, g, _, batch, cov, paths = inc_corner_strata.read(root/"summary/corners")
    paths.extend([audit, cases])
    with cases.open(newline="") as f:
        data, geometry = parse(csv.DictReader(f), ids, batch, a8)
    groups = inc_corner_strata.strata(*cov)
    strata = {k: groups[k] for k in ("all", "both100", "both_zero")}
    require([int(z.sum()) for z in strata.values()] == [720, 123, 75], "unexpected strata sizes")
    qs = np.array([a8["core12.pool"][p]["code"] == "QS" for p in ids])
    require(qs.sum() == 208, "expected 208 QS binary views")
    strata.update(QS_view=qs, nonQS_view=~qs)
    return data, geometry, ids, products, g, strata, {str(p): digest(p) for p in paths}


def summarize(values, keep, g, weights):
    """Pair-weighted mean. One multinomial weight per product, shared by all arms."""
    sample = np.where(keep, values, np.nan)
    draws, products = inc_corner_strata.weighted(sample, g, weights)
    use = np.isfinite(draws[1:])
    require(keep.any() and use.any(), "empty stratum")
    lo, hi = np.quantile(draws[1:][use], [.025, .975])
    same(draws[0], values[keep].mean(), "pair-weighted mean")
    return dict(value=float(draws[0]), lo=float(lo), hi=float(hi), draws=int(use.sum()),
                products=int(np.isfinite(products).sum()), positive=int((products > 1e-12).sum()),
                negative=int((products < -1e-12).sum())), products


def changes(before, after):
    """Invalid answers are a third state. Record actual Yes increases/decreases separately."""
    n = len(before)
    require(n == len(after), "unequal transition denominators")
    counts = {(a, b): int(((before == a) & (after == b)).sum())
              for a in ("No", "Yes", "invalid") for b in ("No", "Yes", "invalid")}
    require(sum(counts.values()) == n, "unknown transition")
    return dict(yes_before=int((before == "Yes").sum()), yes_after=int((after == "Yes").sum()),
                **{a+"_to_"+b: x for (a, b), x in counts.items()})


def responses(output, subset, label, support, data, g, weights):
    header = dict(support=support, stratum=label, n=int(subset.sum()))
    for mask in MASKS:
        for ref in REFERENCES:
            for mode in MODES:
                m, pred = data[support, ref, mask, mode]
                summary, _ = summarize(m, subset, g, weights)
                calls = pred[subset]
                output["main"].append(dict(**header, reference=ref, mask=mask, mode=mode,
                    yes=int((calls == "Yes").sum()), no=int((calls == "No").sum()),
                    invalid=int((calls == "invalid").sum()), **summary))
            for before, after in FLIP_PATHS:
                a, b = (data[support, ref, mask, key][1][subset] for key in (before, after))
                output["flips"].append(dict(**header, reference=ref, mask=mask, before=before,
                                            after=after, **changes(a, b)))
        for mode in MODES:
            a, b = (data[support, ref, mask, mode][1][subset] for ref in REFERENCES)
            output["flips"].append(dict(**header, reference="pool_to_full", mask=mask,
                                        before=mode, after=mode, **changes(a, b)))


def estimate(data, geometry, ids, products, g, strata, weights):
    output = {k: [] for k in ("main", "effects", "products", "flips", "paired")}
    for support in SUPPORTS:
        scores = {(r, a): {key: data[support, r, a, key][0] for key in MODES}
                  for r in REFERENCES for a in MASKS}
        by = effects(scores)
        for mask in MASKS:
            for j, pid in enumerate(ids):
                row = dict(support=support, pair_id=pid, product=products[g[j]], mask=mask,
                           coverage=geometry[support, mask, pid][1])
                row.update({"delta_"+key: float(vec[j]) for key, vec in by["delta", mask].items()})
                output["paired"].append(row)
        for label, keep in strata.items():
            responses(output, keep, label, support, data, g, weights)
            counts = np.bincount(g[keep], minlength=len(products))
            for (ref, mask), terms in by.items():
                for metric, vec in terms.items():
                    key = dict(support=support, stratum=label, reference=ref, mask=mask, metric=metric)
                    summary, values = summarize(vec, keep, g, weights)
                    output["effects"].append(dict(**key, n=int(keep.sum()), **summary))
                    if ref == "delta":
                        for j in np.flatnonzero(counts):
                            output["products"].append(dict(**key, product=products[j],
                                n=int(counts[j]), value=float(values[j])))
    return output


def check_a8(root, effects_table):
    """Reproduce the two A8 interaction intervals on both supports for every mask."""
    checks = 0
    for i, support in enumerate(SUPPORTS, 1):
        path = root/f"summary/corners/interaction{i}.csv"
        with path.open(newline="") as f:
            old = {z["metric"]: z for z in csv.DictReader(f) if z["contrast"] == "QR"}
        for row in effects_table:
            if (row["support"] != support or row["stratum"] != "all" or row["reference"] != "delta"
                    or row["metric"] not in ("A8_D", "A8_C")):
                continue
            source = old[row["metric"][-1]]
            require(int(source["n"]) == row["n"] == 720 and
                    int(source["draws"]) == row["draws"] == DRAWS, "A8 denominators")
            for key in ("value", "lo", "hi"):
                same(row[key], float(source[key]), f"A8 {support} {row['metric']} {key}")
                checks += 1
    require(checks == len(SUPPORTS)*len(MASKS)*2*3, "missing A8 controls")
    return checks


def run(root, out):
    if out.exists():
        raise FileExistsError(out)
    data, geometry, ids, products, g, strata, hashes = read(root)
    weights = inc_stats.bootstrap(len(products), DRAWS, SEED)
    output = estimate(data, geometry, ids, products, g, strata, weights)
    checks = check_a8(root, output["effects"])
    require(all(digest(path) == h for path, h in hashes.items()), "inputs changed")
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in output.items():
        table(out/(name+".csv"), rows)
    sources = [Path(__file__).with_name(name+".py") for name in
               ("inc_carrier_stats", "inc_corner_strata", "inc_stats", "inc_account", "runlog", "config")]
    write_json(out/"audit.json", dict(
        passed=True, command=shlex.join(sys.orig_argv), python=sys.version, numpy=np.__version__,
        inputs=hashes, source={str(path): digest(path) for path in sources},
        sha={file+".csv": digest(out/(file+".csv")) for file in output},
        rows={k: len(v) for k, v in output.items()}, products=products.tolist(),
        cases=len(data)*len(ids), n={k: int(z.sum()) for k, z in strata.items()},
        draws=DRAWS, seed=SEED, a8_control_fields=checks,
        scope="Y exploratory binary scores. Hybrids have no task labels. V and N are paired "
              "different objects. T is the next pair's normal within product and camera. "
              "B uses the previous pair's V core. Frozen merged rows can encode the full image.",
        design="Pair means. Percentile 95% intervals resample whole products with multiplicity. "
               "One draw shared across all terms, supports and fixed donor assignments. "
               "positive/negative count products with mean above/below zero (tolerance 1e-12).",
        strata="Both supports' own V core covers all (tolerance 1e-12) or none of the mask. "
               "QS_view uses binary image code, including the view without a type question. "
               "The same pair subsets apply to every mask and mode, including T.",
        endpoints="main gives mean m and first answers. Flips use actual before to after order, "
                  "including deletion VV to NV. Invalid answers remain separate. "
                  "Every VV, NN, TT and own short endpoint was checked against A8.",
        primary="effects: reference=delta is full minus pool. mask=V-B subtracts the blind result "
                "within each pair. Primary metric K, with K_insert=VN-NN, K_removed=VV-NV "
                "and K_on_T=VT-NT. O_on_T=TV-TN. N-B uses the same blind control.",
        decomposition="K and O average both marginal directions. D=K+O. D_S uses a common mask "
                      "on short v,n and D_self uses each image's own. A8_D equals K_minus_D_S "
                      "+ O + D_S_minus_D_self. A8_C compares corresponding midpoint shifts. "
                      "paired and products contain full minus pool.",
        joint="joint_net=(VV+NN-VN-NV)-(NN+TT-NT-TN). This normal seam control cannot remove "
              "all pose, insertion dose, or image identity effects."))
    print(out, {k: len(v) for k, v in output.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.root.resolve(), args.out.resolve())
