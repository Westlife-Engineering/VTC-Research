"""O4. CPU-only paired analysis of native binary read order on X.

Each physical arm is scored and calibrated separately. A complementary
pair is an arithmetic mean of finished estimates on each shared draw.
"""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from .config import EXP, NO, YES, digest
from .inc_account import table
from .inc_cascade import ARM, X_MANIFEST
from .inc_fuse import cohort, read, require, sha
from .inc_fuse_stats import METRICS, SUPPORTS, bootstrap, decisions
from .inc_geom_fuse import fit
from .runlog import write_json

DRAWS, SEED = 4000, 42
ROLES = ("visible", "normal")
ARMS = ("F", "R", "FR", "RF", "F14R14", "R14F14", "mask", "cut")
MEANS = dict(static=("F", "R"), alternate=("FR", "RF"), once=("F14R14", "R14F14"))
COMPARISONS = (("alternate", "static"), ("once", "static"), ("alternate", "once"),
               ("R", "F"), ("FR", "F"), ("RF", "R"), ("F14R14", "F"), ("R14F14", "R"),
               ("FR", "F14R14"), ("RF", "R14F14"), ("FR", "RF"), ("F14R14", "R14F14"),
               ("mask", "F"), ("cut", "mask"), ("cut", "F"))
METHODS = {"m": 1, "m+g16": 2}


def index(rows, pairs):
    data, geom = {}, {}
    tokens = {YES: "Yes", NO: "No"}
    for r in rows:
        key = s, arm, pid, role = tuple(r[k] for k in ("support", "arm", "pair_id", "role"))
        require(key not in data and s in SUPPORTS and arm in ARMS and pid in pairs and role in ROLES,
                f"unknown or duplicate {key}")
        p = pairs[pid]
        view = p[role]["view_id"]
        require(r["view_id"] == view and r["question_id"] == view+"::binary"
                and r["support_view_id"] == p["support"][s]
                and all(r[k] == p[k] for k in ("batch", "product", "camera")), f"identity {key}")
        first, lib = int(r["first_token"]), int(r["library_token"])
        require(r["truth"] == ("Yes" if role == "visible" else "No")
                and r["pred"] == tokens.get(first, "") and r["library"] == tokens.get(lib, "")
                and all(r[k] in ("Yes", "No", "") for k in ("strict", "period"))
                and int(r["yes"]) == (r["pred"] == "Yes") and int(r["invalid"]) == (not r["pred"])
                and int(r["correct"]) == (r["pred"] == r["truth"]) and int(r["tie"]) in (0, 1)
                and int(r["changed_tie"]) == (first != lib), f"binary reading {key}")
        g, margin = float(r["g16"]), float(r["m"])
        require((int(r["rows_query"]), int(r["rows_ref"])) == (12, 16)
                and margin == float(r["logp_yes"])-float(r["logp_no"]), f"budget or margin {key}")
        require(np.isfinite([margin, g]).all() and geom.setdefault((s, pid, role), g) == g,
                f"score or geometry {key}")
        data[key] = r
    require(len(data) == len(pairs)*len(SUPPORTS)*len(ARMS)*2, "incomplete O4 block")
    return data


def load(root):
    proof = {}
    pairs, _, manifest = cohort(root/"dataset/data", proof)
    cells = Counter((p["batch"], p["product"], p["camera"]) for p in pairs.values())
    require(manifest == X_MANIFEST and len(cells) == 180 and set(cells.values()) == {2}, "X coverage")

    def source(name):
        folder = root/"summary"/name
        meta = json.loads(read(folder/"audit.json", proof))
        raw = read(folder/"cases.csv", proof)
        require(meta["manifest"] == manifest and meta["sha"]["cases.csv"] == sha(raw), "source "+name)
        if name == "cycle":
            require(meta["n"] == len(pairs) and meta["source"] == str(root/"dataset"), "O4 cohort")
        return csv.DictReader(raw.decode().splitlines())

    data = index(source("cycle"), pairs)
    base = {}
    for r in source("geom-fuse"):
        if r["arm"] != ARM or r["method"] not in METHODS or r["policy"] != "batch":
            continue
        key = s, method, pid = r["support"], r["method"], r["pair_id"]
        require(key not in base and pairs[pid]["support"][s] == r["support_view"], "F donor")
        for side, role in zip(("v", "n"), ROLES):
            row = data[s, "F", pid, role]
            require(float(row["m"]) == float(r["margin_"+side])
                    and float(row["g16"]) == float(r["g16_"+side]), "F scores changed")
        base[key] = r
    require(base.keys() == set(product(SUPPORTS, METHODS, pairs)), "F gate coverage")
    return pairs, data, base, proof


def calibrate(ids, products, groups, batches, active, donor, method, fixed, weights):
    """LOPO by batch. Fixed uses the original F normalization and cutoffs on every draw."""
    ncol = METHODS[method]
    folds, rows = {}, [None]*len(ids)
    for batch, j in product(np.unique(batches), range(len(products))):
        held = np.flatnonzero((groups == j) & (batches == batch))
        pool = np.flatnonzero((groups != j) & (batches == batch))
        require(len(held) == 10 and len(pool) == 170, "expected 17 donor products in each batch")
        x, cuts, mean, sd = fit(donor[pool, 1, :ncol], active[held, :, :ncol])
        folds[batch, products[j]] = dict(batch=batch, product=products[j], n_fit=len(pool), n_pool=len(pool),
            n_donor_products=17, n_held=len(held), n_input=len(held),
            fit_sha=sha("\n".join(ids[i] for i in pool).encode()), means=mean.tolist(), sd=sd.tolist(), **cuts)
        for i, (v, n) in zip(held, x, strict=True):
            (mv, gv), (mn, gn) = active[i]
            rows[i] = dict(pair_id=ids[i], batch=batch, product=products[j], v=v, n=n, **cuts,
                           margin_v=mv, margin_n=mn, strength_v=gv, strength_n=gn)
            for t in (10, 5):
                rows[i]["hit"+str(t)] = int(v > cuts["t"+str(t)])
                rows[i]["fp"+str(t)] = int(n > cuts["t"+str(t)])
    point = np.array([[z[k] for k in METRICS] for z in rows])
    if fixed:
        counts = weights[:, groups] @ point
    else:
        flags, valid = decisions(rows, folds, groups, weights, "m" if ncol == 1 else "z", "batch")
        counts = np.einsum("di,dij->dj", weights[:, groups], flags, dtype=np.int64).astype(float)
        counts[~valid] = np.nan
    require(np.array_equal(counts[0], point.sum(0)), "gate estimates disagree")
    return rows, folds.values(), counts


def readings(raw):
    """Return pair outcomes, including invalid responses as incorrect."""
    def col(k, dtype=float):
        return np.array([[r[k] for r in pair] for pair in raw], dtype=dtype)
    m = col("m")
    v, n = m.T
    events = dict(rank=v>n, rank_tie=v==n, both_correct=col("correct").all(1))
    for side, tag in enumerate(("V_", "N_")):
        for k in ("yes", "invalid", "correct", "tie", "changed_tie"):
            events[tag+k] = col(k, int)[:, side]
        for k in ("strict", "period", "library"):
            ans = col(k, str)[:, side]
            events[tag+k+"_yes"] = ans == "Yes"
            events[tag+k+"_invalid"] = ans == ""
            events[tag+k+"_correct"] = ans == col("truth", str)[:, side]
    return np.stack((m, col("g16")), axis=-1), dict(D=v-n, C=(v+n)/2, V_m=v, N_m=n), events


def auc(scores):
    diff = scores[:, None, 0] - scores[None, :, 1]
    return ((diff > 0).sum() + .5*(diff == 0).sum()) / diff.size


def per_product(m, vectors, groups, cameras, batches):
    result = defaultdict(list)
    for j in np.unique(groups):
        held = groups == j
        for name, values in vectors.items():
            result[name].append(values[held].mean())
        result["within_auc"].append(auc(m[held]))
        for name, col in (("camera_auc", cameras), ("batch_within_auc", batches)):
            result[name].append(np.mean([auc(m[held & (col == c)]) for c in np.unique(col[held])]))
    return {k:np.asarray(v) for k,v in result.items()}


def arm_stats(tabs, s, arm, data, base, layout, weights, original):
    ids, products, groups, cameras, batches = layout
    ctx = dict(support=s, arm=arm)
    raw = [[data[s, arm, i, role] for role in ROLES] for i in ids]
    values, vectors, events = readings(raw)
    if arm == "F":
        original = values
    require(np.array_equal(original[..., 1], values[..., 1]), "geometry drift")
    cases = [dict(**ctx, pair_id=i, product=products[groups[j]], camera=cameras[j], batch=batches[j],
                  view_v=v["view_id"], view_n=n["view_id"], support_view_id=v["support_view_id"])
             for j, (i, (v,n)) in enumerate(zip(ids, raw, strict=True))]
    gate_draws = {}
    for policy, method in product(("batch", "fixed"), METHODS):
        fixed = policy == "fixed"
        donor = original if fixed else values
        rows, folds, counts = calibrate(ids, products, groups, batches, values, donor, method, fixed, weights)
        tabs["folds"].extend(dict(**ctx, policy=policy, method=method, **z) for z in folds)
        prefix = policy+"_"+method+"_"
        for z, r in zip(cases, rows, strict=True):
            for k in ("v", "n", "t10", "t5"):
                z[prefix+k] = r[k]
            if arm == "F":
                old = base[s, method, r["pair_id"]]
                require(all(r[k] == float(old[k]) for k in ("v","n","t10","t5",*METRICS)), "F gate drift")
        for j, metric in enumerate(METRICS):
            events[prefix+metric] = np.array([z[metric] for z in rows])
            gate_draws[prefix+metric] = counts[:, j]/len(ids)
    all_values = {**vectors, **events}
    for j, z in enumerate(cases):
        z.update({k:x[j] for k,x in all_values.items()})
    tabs["cases"].extend(cases)
    block = per_product(values[..., 0], all_values, groups, cameras, batches)
    samples = {k:weights @ x / len(products) for k,x in block.items()}
    samples.update(gate_draws)
    return values, events, block, samples


def means(arms):
    for name, (left, right) in MEANS.items():
        arms[name] = {k:(x+arms[right][k])/2 for k,x in arms[left].items()}


def changes(before, after):
    a, b = before.astype(bool), after.astype(bool)
    return dict(n=len(a), before=int(a.sum()), after=int(b.sum()), added=int((~a & b).sum()),
                lost=int((a & ~b).sum()), both=int((a & b).sum()), neither=int((~a & ~b).sum()))


def summarize(tabs, s, layout, events, blocks, samples):
    ids, products, groups, _, _ = layout
    means(blocks)
    means(samples)
    for arm, cols in samples.items():
        ctx = dict(support=s, arm=arm)
        flags = events["F"].keys()
        tabs["main"].append(dict(**ctx, n=len(ids), **{
            k: round(float(x[0])*len(ids), 1) if k in flags else x[0] for k,x in cols.items()}))
        for j, p in enumerate(products):
            size = int((groups == j).sum())
            tabs["product"].append(dict(**ctx, product=p, n=size, **{
                k: round(float(x[j])*size, 1) if k in flags else x[j] for k,x in blocks[arm].items()}))
    for arm, ref in COMPARISONS:
        ctx = dict(support=s, arm=arm, reference=ref)
        for k,x in samples[arm].items():
            y = samples[ref][k]
            delta = x-y
            draws = delta[1:][np.isfinite(delta[1:])]
            require(len(draws), "no valid paired draws")
            lo, hi = np.quantile(draws, [.025,.975])
            diff = blocks[arm][k]-blocks[ref][k]
            tabs["paired"].append(dict(**ctx, metric=k, n=len(ids), value=x[0], baseline=y[0],
                contrast=delta[0], lo=lo, hi=hi, draws=len(draws),
                products_higher=int((diff>1e-12).sum()), products_lower=int((diff< -1e-12).sum())))
            if arm in events and k in events[arm]:
                tabs["transitions"].append(dict(**ctx, metric=k, **changes(events[ref][k], events[arm][k])))


def numerics(s, data, ids):
    a, b = ([data[s, arm, pid, role] for pid, role in product(ids, ROLES)] for arm in ("mask", "F"))
    fields = ("pred","first_token","strict","period","library","tie","changed_tie","answer_sha256")
    result = dict(support=s, n=len(a), **{k+"_changed":sum(x[k]!=y[k] for x,y in zip(a,b))
                                         for k in fields})
    for k in ("m", "logp_yes", "logp_no"):
        diff = np.abs([float(x[k])-float(y[k]) for x,y in zip(a,b)])
        result[k+"_changed"] = int((diff > 0).sum())
        result[k+"_max_abs"] = float(diff.max())
    return result


def primary(tabs):
    ci = {(r["support"], r["arm"], r["reference"]):r for r in tabs["paired"] if r["metric"]=="within_auc"}
    main = {(r["support"], r["arm"]):r for r in tabs["main"]}
    checks = {r["support"]:r for r in tabs["numerics"]}
    paths = (("alternate","static","FR","F"), ("alternate","static","RF","R"),
             ("once","static","F14R14","F"), ("once","static","R14F14","R"), ("cut","mask","cut","mask"))
    for s, (a, b, arm, ref) in product(SUPPORTS, paths):
        row = ci[s,a,b]
        hit, fp = (main[s,arm]["batch_m_"+k]-main[s,ref]["batch_m_"+k] for k in ("hit10","fp10"))
        rank = bool(row["contrast"] >= .02-1e-12 and row["lo"] > 1e-12)
        gate = bool(100*hit >= 5*row["n"] and fp <= 0)
        ok = arm != "cut" or not any(v for k,v in checks[s].items() if k.endswith("_changed"))
        tabs["decision"].append(dict(support=s, arm=arm, reference=ref, rank_arm=a, rank_reference=b,
            auc_delta=row["contrast"], lo=row["lo"], hi=row["hi"], n=row["n"], added_net=hit,
            fp_net=fp, rank_pass=rank, gate_pass=gate, control_pass=ok, passed=gate and rank and ok))
    return {arm:all(z["passed"] for z in tabs["decision"] if z["arm"]==arm) for _,_,arm,_ in paths}


def aggregate(pairs, data, base, weights):
    ids = sorted(pairs)
    products, groups = np.unique([pairs[i]["product"] for i in ids], return_inverse=True)
    cameras, batches = (np.array([pairs[i][k] for i in ids]) for k in ("camera", "batch"))
    require(len(products)==18 and np.all(np.bincount(groups)==20) and len(np.unique(batches))==2,
            "unbalanced X")
    layout = ids, products, groups, cameras, batches
    tabs = defaultdict(list)
    for s in SUPPORTS:
        events, blocks, samples, original = {}, {}, {}, None
        for arm in ARMS:
            values, events[arm], blocks[arm], samples[arm] = arm_stats(
                tabs, s, arm, data, base, layout, weights, original)
            if arm == "F":
                original = values
        summarize(tabs, s, layout, events, blocks, samples)
        tabs["numerics"].append(numerics(s, data, ids))
    return tabs, primary(tabs)


def run(root, out):
    require(not out.exists() and out.parent.is_dir(), "use new output directory")
    pairs, data, base, proof = load(root)
    weights = bootstrap(18, DRAWS, SEED)
    tabs, passed = aggregate(pairs, data, base, weights)
    out.mkdir()
    for k, rows in tabs.items():
        table(out/(k+".csv"), rows)
    modules = ("inc_cycle_stats","inc_cascade","inc_fuse","inc_fuse_stats","inc_geom_fuse",
               "inc_account","config","runlog")
    write_json(out/"audit.json", dict(command=shlex.join(sys.orig_argv), manifest=X_MANIFEST, inputs=proof,
        modules={k:digest(EXP/"e002"/(k+".py")) for k in modules}, numpy=np.__version__,
        sha={k+".csv":digest(out/(k+".csv")) for k in tabs}, counts={k:len(v) for k,v in tabs.items()},
        pairs=len(pairs), source_rows=len(data), means=MEANS, draws=DRAWS, seed=SEED,
        weights_sha=sha(weights.tobytes()), both_supports=passed,
        scope="O4 discovery X, binary only. Main and product tables use counts for events and fractions "
              "for AUC. Complementary means average separately scored arms. Paired contrasts use fractions "
              "for all rates. D=V-N, C=(V+N)/2, rank strict V>N. Within AUC splits ties across all "
              "V by N inside each product. Camera and batch AUC average smaller blocks within product. "
              "Transition counts are for physical arms only. Shared 95% percentile draws resample products. "
              "Batch refits remove all held copies and fit on other same-batch normals with multiplicity. "
              "Fixed keeps original F fold moments and thresholds unchanged. Strict > descending index "
              "floor(n*target/100), m raw or m+g16 sum of population z scores. FR is the primary arm. "
              "RF and both single-switch arms are controls. Cut requires unchanged mask vs F. "
              "Decision requires both supports, rank delta >=.02 with lower bound >0 and batch m 10% "
              "hit gain >=.05 with no FP increase. A passing once control limits attribution."))
    print(out, passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.out.resolve())
