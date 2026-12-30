"""F6. Score-only controls. --root X --cases X/summary/short/cases.csv --reverse --out NEW.

A different run can reuse X normal-only thresholds via --frozen NEW.
No inference, image decoding, learned weights or edits to generated answers.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_fuse as f
from . import inc_fuse_stats as stats
from .inc_fuse import require

GEOM = ("h16", "g16", "g24")
SUPPORTS = stats.SUPPORTS
EVENTS = stats.METRICS
PRIMARY = ("m+h16", "m+g16")
# Singleton scores are raw. Multi-component scores sum column z values.
METHODS = {
    "h16": ("h16",), "g16": ("g16",), "gg": ("g16", "g24"), "global16": ("global16",),
    "m": ("margin",), "m+h16": ("margin", "h16"), "m+g16": ("margin", "g16"),
    "m+global16": ("margin", "global16"), "m+gg": ("margin", "g16", "g24"),
    "m+2g16": ("margin", "g16", "g16"), "2m+gg": ("margin", "margin", "g16", "g24"),
}
SCHEMA = "e002-F6-v1"


def read_data(root, cases, features, arms, hashes):
    source = root/"dataset"
    pairs, groups, manifest = f.cohort(source/"data", hashes)
    names = tuple("qwen."+key+".4" for key in GEOM)
    tables = {}
    duplicate = {}
    for path in (*features, *cases):
        meta = json.loads(f.read(path.with_name("audit.json"), hashes))
        require(meta["source"] == str(source), f"source mismatch {path}")
        part, _ = f.tables([path], pairs, manifest, (*names, *arms), hashes)
        for (sup, key), rows in part.items():
            if key in names:
                require(meta["support"] == sup, "wrong geometric support")
                key = key.split(".")[1]
            if key not in (*GEOM, *arms):
                continue
            require(set(rows) == pairs.keys(), f"incomplete {sup} {key}")
            at = (sup, key)
            require(tables.setdefault(at, rows) == rows, f"conflicting values {at}")
            duplicate.setdefault(sup+"/"+key, []).append(str(path.resolve()))
    require(all((s, key) in tables for s in SUPPORTS for key in (*GEOM, *arms)), "missing arm/support")
    return pairs, groups, manifest, tables, duplicate


def top4(layer):
    g = layer["g"].numpy().astype(float)
    a = layer["f_global"]["dev"].numpy().astype(float)
    local = layer["f_local"]["worst"].numpy()
    same = layer["f_global"]["distances"].numpy()[np.arange(len(g)), local]
    idx = np.argsort(-g, kind="stable")[:4]
    jdx = np.argsort(-a, kind="stable")[:4]
    err = float(abs(g-same).max())
    require(err <= 1e-5 and np.all(g <= a+1e-5) and g[idx].mean() <= a[jdx].mean()+1e-5,
            "g16 vs unrestricted global match failed")
    return dict(g16=float(g[idx].mean()), global16=float(a[jdx].mean()), overlap=len(set(idx)&set(jdx)),
                g_cells=idx.tolist(), global_cells=jdx.tolist(), max_gemm_error=err,
                max_g_minus_global=float((g-a).max()))


def reverse_features(root, pairs, manifest, tables, hashes):
    from . import inc_reverse as rev
    source = root/"dataset"
    meta = json.loads(f.read(root/"summary/reverse/audit.json", hashes))
    require(meta["manifest"] == manifest == rev.MANIFEST and meta["rules"] == rev.RULES and
            meta["source"] == str(source) and meta["cache"] == str(root/"cache") and
            meta["records"] == 4*len(pairs), "unverified reverse source")
    items = {i["view_id"]:i for i in map(json.loads, f.read(source/"data/items.jsonl", hashes).splitlines())}
    records = []
    for support in SUPPORTS:
        values = tables[support, "global16"] = {}
        for pid, p in sorted(pairs.items()):
            ref = p["support"][support]
            scores = []
            for side, role in enumerate(("visible", "normal")):
                view = p[role]["view_id"]
                data = rev.load_record(source, items[view], support, ref, root/"cache")
                r = top4(data["h16"])
                require(r["g16"] == tables[support, "g16"][pid][side], "incorrect g16.4 parent")
                scores.append(r["global16"])
                fp = rev.path_for(source, view, support)
                records.append(dict(pair_id=pid, support=support, role=role, view_id=view, support_view=ref,
                                    path=str(fp), sha256=rev.digest(fp), content_sha256=data["content_sha256"], **r))
            values[pid] = tuple(scores)
    return records


def restore(folder, pairs, groups, keys, hashes):
    """Read only previously sealed scores. Never pool the new cohort with calibration rows."""
    audit = json.loads(f.read(folder/"audit.json", hashes))
    require(audit["schema"] == SCHEMA and not audit["frozen"], "expected initial independent calibration")
    source = Path(audit["root"])/"dataset/data"
    old, seen, manifest = f.cohort(source, hashes)
    require(manifest == audit["manifest"] and seen.isdisjoint(groups) and old.keys().isdisjoint(pairs),
            "frozen cohort overlap or manifest mismatch")
    refs = {}
    for p in (*old.values(), *pairs.values()):
        loc = p["product"], p["camera"]
        require(refs.setdefault(loc, p["support"]) == p["support"], "support reassignment")
    require({p["product"] for p in old.values()} == {p["product"] for p in pairs.values()}, "product mismatch")
    raw = f.read(folder/"inputs.csv", hashes)
    require(f.sha(raw) == audit["sha"]["inputs.csv"], "invalid frozen inputs")
    tables = defaultdict(dict)
    for r in csv.DictReader(raw.decode().splitlines()):
        key = r["support"], r["key"]
        pid = r["pair_id"]
        require(pid in old and pid not in tables[key] and r["support_view"] == old[pid]["support"][key[0]],
                "invalid frozen score key")
        tables[key][pid] = (float(r["v"]), float(r["n"]))
    require(all(k in tables and tables[k].keys() == old.keys() for k in keys), "missing frozen source")
    return old, tables


def fit(train, held):
    require(np.isfinite(train).all() and np.isfinite(held).all(), "invalid observations")
    mean, sd = train.mean(0), train.std(0)
    if train.shape[1] == 1:
        scores, calibration = held[..., 0], train[:, 0]
    else:
        require((np.ptp(train, axis=0) > 0).all() and (sd > 0).all(), "undefined normal z score")
        scores = ((held-mean)/sd).sum(-1)
        calibration = ((train-mean)/sd).sum(-1)
    cuts = {"t"+str(t):f.cutoff(calibration, t) for t in f.TARGETS}
    return scores, cuts, mean, sd


def evaluate(pairs, tables, arms, frozen=None):
    rows, folds = [], []
    batches = defaultdict(list)
    for pid, p in sorted(pairs.items()):
        batches[p["batch"]].append(pid)
    for policy, (ref, prior) in [("batch", (pairs, tables))] + ([("frozen", frozen)] if frozen else []):
        for batch, ids in batches.items():
            pool = ids if policy == "batch" else sorted(ref)
            products = sorted({pairs[i]["product"] for i in ids})
            require(len(products) == 18, "incomplete product coverage")
            for product in products:
                held = [i for i in ids if pairs[i]["product"] == product]
                others = [i for i in pool if ref[i]["product"] != product]
                require(len({ref[i]["product"] for i in others}) == 17, "incomplete donors")
                digest = f.sha("\n".join(others).encode())
                for support in SUPPORTS:
                    for method, components in METHODS.items():
                        if "global16" in components and (support, "global16") not in tables:
                            continue
                        for arm in arms if "margin" in components else ("geometry",):
                            keys = [(support, arm if c=="margin" else c) for c in components]
                            train = np.array([[prior[k][pid][1] for k in keys] for pid in others])
                            x = np.array([[tables[k][pid] for k in keys] for pid in held]).transpose(0, 2, 1)
                            val, cuts, mean, sd = fit(train, x)
                            context = dict(support=support, arm=arm, method=method, policy=policy, batch=batch,
                                           product=product)
                            folds.append(dict(**context, n_fit=len(others), n_pool=len(others), n_donor_products=17,
                                              n_held=len(held), n_input=len(held), fit_sha=digest, **cuts,
                                              means=mean.tolist(), sd=sd.tolist()))
                            for pid, (v, n) in zip(held, val):
                                p = pairs[pid]
                                row = dict(**context, pair_id=pid, camera=p["camera"], bin=p["bin"], code=p["code"],
                                           support_view=p["support"][support], v=v, n=n, **cuts)
                                for t in f.TARGETS:
                                    row["hit"+str(t)] = int(v > cuts["t"+str(t)])
                                    row["fp"+str(t)] = int(n > cuts["t"+str(t)])
                                for key in ("margin", *GEOM, "global16"):
                                    table = tables.get((support, arm if key=="margin" else key))
                                    if table:
                                        row[key+"_v"], row[key+"_n"] = table[pid]
                                rows.append(row)
    return rows, folds


def summarize(rows):
    group = defaultdict(list)
    base = {}
    def key(r):
        return r["support"], r["policy"], r["arm"], r["pair_id"]
    for r in rows:
        if r["method"] in ("h16", PRIMARY[0]):
            require(key(r) not in base, "duplicate primary control")
            base[key(r)] = r
    for r in rows:
        for e in EVENTS:
            r["delta_"+e] = r[e] - base[key(r)][e]
        for axis in ("all", "batch", "product", "bin", "code"):
            group[(*key(r)[:3], r["method"], axis, r.get(axis, "*"))].append(r)
    for (support, policy, arm, method, axis, level), entries in group.items():
        out = dict(support=support, policy=policy, arm=arm, method=method, axis=axis, level=level, n=len(entries),
                   reference=base[key(entries[0])]["method"], wins=sum(r["v"]>r["n"] for r in entries),
                   ties=sum(r["v"]==r["n"] for r in entries))
        if axis in ("all", "batch"):
            for fields in (("product",), ("batch","product"), ("product","camera")):
                blocks = defaultdict(list)
                for r in entries:
                    blocks[tuple(r[k] for k in fields)].append(r)
                out["_".join(fields)+"_auc"] = float(np.mean([f.auc(v) for v in blocks.values()]))
        for e in EVENTS:
            if axis in ("bin", "code") and e.startswith("fp"):
                continue
            out[e] = sum(r[e] for r in entries)
            out[e+"_add"] = sum(r["delta_"+e]>0 for r in entries)
            out[e+"_drop"] = sum(r["delta_"+e]<0 for r in entries)
        yield out


def intervals(rows, folds, arms, draws, seed):
    """Reuse F3 refit machinery for the two primary, two-component scores."""
    by, lookup = defaultdict(dict), defaultdict(dict)
    for target, records in ((by, rows), (lookup, folds)):
        for r in records:
            arm, m = r["arm"], r["method"]
            if arm not in arms or m not in PRIMARY:
                continue
            data = target[arm, r["policy"], r["support"], m]
            if target is by:
                k, feat = r["pair_id"], m[2:]
                value = dict(r, strength_v=r[feat+"_v"], strength_n=r[feat+"_n"])
            else:
                k = r["batch"], r["product"]
                value = dict(r, m_mean=r["means"][0], d_mean=r["means"][1], m_sd=r["sd"][0], d_sd=r["sd"][1])
            require(k not in data, "duplicate case/fold")
            data[k] = value
    require(by and set(by) == set(lookup), "missing CI inputs")
    template = next(iter(by.values()))
    ids = sorted(template)
    products, product = np.unique([template[i]["product"] for i in ids], return_inverse=True)
    weights = stats.bootstrap(len(products), draws, seed)
    mult = weights[:, product]
    den = mult.sum(1)
    samples = {}
    for (arm, policy, support, method), cases in by.items():
        ordered = [cases[i] for i in ids]
        require(all(r["product"] == template[i]["product"] and r["batch"] == template[i]["batch"]
                    for i, r in zip(ids, ordered)), "misaligned CI rows")
        tab = lookup[arm, policy, support, method]
        flags, valid = stats.decisions(ordered, tab, product, weights, "z",
                                       "parent" if policy == "frozen" else "batch")
        counts = np.einsum("di,dij->dj", mult, flags, dtype=np.int64).astype(float)
        counts[~valid] = np.nan
        # F3 summarizes its "z" versus "m". Here both arms use z normalization.
        samples[arm, policy, "m" if method==PRIMARY[0] else "z", support] = counts, flags[0].copy()
    for r in stats.summarize([], samples, den):
        if r["reference"]:
            r.update(method=PRIMARY[1], ref_method=PRIMARY[0], weights_sha=f.sha(weights.tobytes()))
            yield r


def run(args):
    root, out = args.root.resolve(), args.out
    arms, hashes = args.arms, {}
    require(not out.exists(), "use a new output directory")
    require(len(set(arms)) == len(arms) and not set(arms).intersection((*GEOM,"global16","geometry","margin"))
            and all(not a.endswith(".r2") and not a.startswith("qwen.") for a in arms), "invalid arms")
    require(args.draws >= 0 and (not args.draws or set(args.ci_arms) <= set(arms)), "invalid CI selection")
    features = args.features or [root/"summary"/tag/"cases.csv"
                                for tag in ("direct","direct2","g7direct1","g7direct2")]
    pairs, groups, manifest, tables, paths = read_data(root, args.cases, features, arms, hashes)
    reverse = reverse_features(root, pairs, manifest, tables, hashes) if args.reverse else []
    frozen = restore(args.frozen, pairs, groups, tables.keys(), hashes) if args.frozen else None
    cases, folds = evaluate(pairs, tables, arms, frozen)
    summary = list(summarize(cases))
    ci = list(intervals(cases, folds, args.ci_arms, args.draws, args.seed)) if args.draws else []
    inputs = [dict(support=s, key=k, pair_id=i, support_view=pairs[i]["support"][s], v=v, n=n)
              for (s,k), data in sorted(tables.items()) for i,(v,n) in sorted(data.items())]
    outputs = {}
    out.mkdir(parents=True, exist_ok=False)
    for name, records in (("inputs", inputs), ("reverse", reverse), ("cases", cases), ("folds", folds),
                          ("main", [r for r in summary if r["axis"]=="all"]),
                          ("strata", [r for r in summary if r["axis"]!="all"]), ("ci", ci)):
        if records:
            path = out/(name+".csv")
            with path.open("x", newline="") as stream:
                writer = csv.DictWriter(stream, list(dict.fromkeys(k for r in records for k in r)))
                writer.writeheader()
                writer.writerows(records)
            outputs[path.name] = f.sha(path.read_bytes())
    for source in (f.__file__, stats.__file__, __file__):
        f.read(Path(source), hashes)
    audit = dict(schema=SCHEMA, root=str(root), manifest=manifest, inputs=hashes, paths=paths, sha=outputs,
                 command=shlex.join([sys.executable,"-B","-m","e002.inc_geom_fuse",*sys.argv[1:]]),
                 cwd=str(Path.cwd()), numpy=np.__version__, arms=arms, ci_arms=args.ci_arms, draws=args.draws,
                 seed=args.seed, pairs=len(pairs), batches=Counter(p["batch"] for p in pairs.values()),
                 methods=METHODS, reverse_records=len(reverse), frozen=str(args.frozen.resolve()) if frozen else None,
                 protocol="Same support, other 17 products, normal scores only. Batch-specific or all frozen"
                          " source batches pooled. Singleton raw score or sum of z (population SD). Strict"
                          " > descending zero-based floor(n*target/100), 10% primary and 5% secondary.",
                 scope="Exploratory X screen included local/global top4, multiple endpoints and weight controls."
                       " No generated answer is changed. Geometry scores use no LLM call.",
                 differences="Per pair relative to m+h16 for native, h16 for geometry. AUC macro over named cells."
                             " Normal-side metrics omitted for visible type and size strata.",
                 ci="m+g16 minus m+h16. Paired product bootstrap, percentile 95%, all held-product copies"
                    " excluded from batch refit; frozen inputs unchanged. Contrasts are fractions.")
    (out/"audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False)+"\n")
    print(out, audit["batches"], len(cases), "score rows")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "out", "frozen"):
        p.add_argument("--"+name, type=Path, required=name!="frozen")
    p.add_argument("--cases", nargs="+", type=Path, required=True)
    p.add_argument("--features", nargs="+", type=Path)
    p.add_argument("--arms", nargs="+", default=list(f.DEFAULT))
    p.add_argument("--reverse", action="store_true", help="add unrestricted top4 control using X reverse records")
    p.add_argument("--draws", type=int, default=0)
    p.add_argument("--ci-arms", nargs="+", default=["late24.pool"])
    p.add_argument("--seed", type=int, default=42)
    run(p.parse_args())


if __name__ == "__main__":
    main()
