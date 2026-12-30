"""CPU-only matched R1/R2 diagnostics on the frozen expanded discovery cohort.

Run from E002 with --run X --parent R. Optional --extra <R1 folder> <R2 folder>
appends new paired inc_score summaries with distinct arm names on this same cohort.
No thresholds fitted to positives. All support intersections are retrospective.
"""
import argparse
import csv
import hashlib
import json
import os
import shlex
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def check(condition, why):
    if not condition:
        raise ValueError(why)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def keyed(rows, key):
    table = {}
    for row in rows:
        k = key(row)
        check(k not in table, f"duplicate key {k}")
        table[k] = row
    return table


def cases(folder, hashes):
    audit, data = folder/"audit.json", folder/"cases.csv"
    hashes[str(audit)], hashes[str(data)] = digest(audit), digest(data)
    meta = json.loads(audit.read_bytes())
    check(hashes[str(data)] == meta["sha"]["cases.csv"], f"case hash {folder}")
    with data.open(newline="") as f:
        rows = keyed(csv.DictReader(f), lambda r: (r["arm"], r["pair_id"]))
    return rows, meta


def verify_folds(rows, target):
    thresholds = {}
    for product in {r["product"] for r in rows}:
        neg = sorted((float(r["n"]) for r in rows if r["product"] != product), reverse=True)
        thresholds[product] = neg[len(neg)*target//100]
    for r in rows:
        t = thresholds[r["product"]]
        check(t == float(r[f"t{target}"]) and all(
            (float(r[side]) > t) == int(r[f"{key}{target}"])
            for side, key in (("v", "hit"), ("n", "fp"))), "leave-product-out decision")
    return thresholds


def concentration(cells):
    """Fraction of four axial neighbor positions occupied, counting off-grid as empty."""
    s = set(cells)
    check(len(s) == len(cells) and s and min(s) >= 0 and max(s) < 576, "bad cells")
    return sum((c+24 in s) + (c%24 != 23 and c+1 in s) for c in s)/(2*len(s))


def selections(audit, pairs, rows, hashes, support):
    data = {}
    for path, stats in audit["shards"].items():
        if Path(path).name != "native.jsonl":
            continue
        hashes[path] = digest(path)
        check(hashes[path] == stats["sha256"], f"native hash {path}")
        with open(path) as f:
            for line in f:
                z = json.loads(line)
                if z["kind"] != "binary":
                    continue
                arm, pid = z["arm"], z["pair_id"]
                key = (arm + (".r2" if support == "R2" else ""), pid)
                if key not in rows:
                    continue
                s = z["selection"]
                pair = pairs[pid]
                side = {"normal": "n", "visible": "v"}[z["role"]]
                check(z["status"] == "passed" and s["support"] == z["support"] == support
                      and pair["support"][support] == s["support_view_id"]
                      and pair[z["role"]]["view_id"] == z["view_id"]
                      and z["scores"]["Yes"] - z["scores"]["No"] == float(rows[key][side]),
                      "binary raw mismatch")
                cells = s["query_cells"]
                check((arm, pid, side) not in data and len(cells) == z["input"]["rows_query"],
                      "duplicate binary or bad budget")
                data[arm, pid, side] = (set(cells), concentration(cells))
    return data


def load_cohort(run, hashes):
    folder = run/"dataset/data"
    lock = folder/"MANIFEST.sha256"
    hashes[str(lock)] = digest(lock)
    expected = {name: sha for sha, name in (line.split() for line in lock.read_text().splitlines())}
    for name in ("pairs.jsonl", "qc.json", "items.jsonl"):
        hashes[str(folder/name)] = digest(folder/name)
        check(hashes[str(folder/name)] == expected[name], f"manifest mismatch {name}")
    with (folder/"pairs.jsonl").open() as f:
        pairs = keyed(map(json.loads, f), lambda z: z["pair_id"])
    with (folder/"items.jsonl").open() as f:
        items = keyed(map(json.loads, f), lambda z: z["view_id"])
    for b in ("expand_1", "expand_2"):
        path = run/f"config/{b}.json"
        hashes[str(path)] = digest(path)
        ids = json.loads(path.read_bytes())
        check(len(ids) == 180 and sorted(ids) == sorted(i for i in pairs if pairs[i]["batch"] == b), "split")
    check(len(pairs) == 360 and len({r[s]["group_id"] for r in pairs.values()
                                     for s in ("normal", "visible")}) == 720, "cohort")
    qc = keyed((z for z in json.loads((folder/"qc.json").read_bytes())["comparisons"]
                if z["relation"] in ("query-vs-R1-support", "query-vs-R2-support")),
               lambda z: (z["a"], z["b"]))
    for pid, p in pairs.items():
        check(p["support"]["R1"] != p["support"]["R2"], "same support")
        p["code"] = items[p["visible"]["view_id"]]["defect_code"]
        p["bin"] = p["visible"]["area_bin"]
        for side in ("normal", "visible"):
            view = p[side]["view_id"]
            check(items[view]["pair_id"] == pid and p["camera"] == items[view]["camera"], "pair")
            for label in ("R1", "R2"):
                z = qc[view, p["support"][label]]
                check(z["relation"] == f"query-vs-{label}-support" and z["same_camera"], "QC join")
                p[side][label] = max(map(abs, z["shift_cells"]))
    return pairs


def data_sources(run, pairs, extra, hashes):
    result = {}
    grid = {}
    for j, suffix in enumerate(("", ".r2"), 1):
        root = run/"summary"
        whole, audit = cases(root/f"x{j}", hashes)
        check(audit["manifest"] == hashes[str(run/"dataset/data/MANIFEST.sha256")], "wrong cohort")
        combined = {}
        for b in (1, 2):
            part, _ = cases(root/f"x{j}{b}", hashes)
            for key, row in part.items():
                check(pairs[key[1]]["batch"] == f"expand_{b}" and key not in combined, "batch mismatch")
                check(all(whole[key][k] == v for k, v in row.items()
                          if k not in ("hit10","fp10","t10","hit5","fp5","t5")), "batch != full")
                combined[key] = row
        check(combined.keys() == whole.keys(), "incomplete batches")
        coords = selections(audit, pairs, whole, hashes, f"R{j}")
        check(len(coords) == 2*len(whole), "native selections missing")
        for paths in extra:
            add, meta = cases(paths[j-1], hashes)
            check(meta["manifest"] == audit["manifest"] and not (add.keys() & combined.keys()), "extra arm")
            combined.update(add)
            coords.update(selections(meta, pairs, add, hashes, f"R{j}"))
        arms = {a.removesuffix(suffix) for a, pid in combined}
        check(set(combined) == {(a+suffix, pid) for a in arms for pid in pairs}, "incomplete arms")
        for a in arms:
            result[a, j] = [combined[a+suffix, pid] for pid in pairs]
            for row, (pid, pair) in zip(result[a, j], pairs.items()):
                check(all(pair[k] == row[k] for k in ("product","camera","bin","code")), "case metadata")
                check(float(row["v"]) - float(row["n"]) == float(row["D"]), "D")
                for side in ("n","v"):
                    if (a, pid, side) in coords:
                        row[side+"_geo"] = coords[a, pid, side]
            if j == 2:
                for r, s in zip(result[a, 1], result[a, 2]):
                    check(all(r.get(k) == s.get(k) for k in r if k.endswith("_truth")), "support truth")
        path = root/("ground" if j == 1 else "ground2")
        meta = json.loads((path/"audit.json").read_bytes())
        hashes[str(path/"audit.json")] = digest(path/"audit.json")
        hashes[str(path/"cases.csv")] = digest(path/"cases.csv")
        check(meta["sha"]["cases.csv"] == hashes[str(path/"cases.csv")] and
              meta["inputs"][str(root/f"x{j}"/"cases.csv")] == hashes[str(root/f"x{j}"/"cases.csv")],
              "ground inputs")
        with (path/"cases.csv").open() as f:
            grid[j] = keyed((z for z in csv.DictReader(f) if z["gate"] == "own" and z["location"] == "grid"),
                            lambda z: (z["arm"].removesuffix(suffix), z["pair_id"]))
    check({a for a,j in result if j == 1} == arms, "arm mismatch")
    return result, grid


def refit(normal, groups, batches, weights, target):
    """Hold out all copies of a product. Refit separately per batch and support."""
    out = np.empty((len(weights), len(normal)))
    for b in np.unique(batches):
        for i in range(weights.shape[1]):
            held = (batches == b) & (groups == i)
            donors = np.flatnonzero((batches == b) & (groups != i))
            order = donors[np.argsort(-normal[donors])]
            counts = np.cumsum(weights[:, groups[order]], axis=1, dtype=np.int32)
            check(counts[:, -1].min() > 0 and held.any(), "empty fold")
            pos = (counts > counts[:, -1:] * target // 100).argmax(axis=1)
            out[:, held] = normal[order[pos], None]
    return out


def auc(v, n):
    d = v[:, None]-n
    return np.mean((d > 0) + .5*(d == 0))


def transitions(x, y):
    return dict(n=len(x), R1=x.sum(), R2=y.sum(), both=(x & y).sum(), either=(x | y).sum(),
                only_R1=(x & ~y).sum(), only_R2=(~x & y).sum())


def events_for(arm, rows, grid, donor, groups, batches, w, core):
    # Each event matrix has one row per support. Missing questions stay outside its denominator.
    v, n = [np.array([[float(r[k]) for r in side] for side in rows]) for k in ("v", "n")]
    check(np.isfinite(v+n).all(), "missing binary")
    events, resampled = {}, {}
    for label, values in (("hit","V"), ("fp","N")):
        events["raw_"+label] = np.asarray([[r[values+"_binary_pred"] == "Yes" for r in side] for side in rows])
    for key in ("rank", "both_binary", "V_binary","N_binary","V_type","N_type","V_location","N_location",
                "V_joint","N_joint"):
        events[key] = np.asarray([[float(r.get(key) or "nan") for r in side] for side in rows])
    if (arm, rows[0][0]["pair_id"]) in grid[1]:
        for key in ("V_location","N_location","V_joint","N_joint"):
            events["H24vote_"+key] = np.asarray([[float(grid[j][arm, r["pair_id"]][key] or "nan")
                                                for r in side] for j,side in enumerate(rows, 1)])
            check(np.array_equal(np.isnan(events[key]), np.isnan(events["H24vote_"+key])), "grid denominator")
    for t in (10, 5):
        if donor:
            threshold = verify_folds(donor, t)
            frozen = np.array([threshold[r["product"]] for r in rows[0]])
            events[f"parent{t}_hit"], events[f"parent{t}_fp"] = v > frozen, n > frozen
        th = [refit(x, groups, batches, w, t) for x in n]
        for j, part in enumerate(rows):
            if core:
                check(np.array_equal(th[j][0], [float(r[f"t{t}"]) for r in part]), "refitted threshold")
        for k, x, op in (("hit",v,np.logical_and), ("fp",n,np.logical_or)):
            key = f"batch{t}_{k}"
            a, b = x[0] > th[0], x[1] > th[1]
            events[key] = np.stack([a[0],b[0]])
            if core:
                check(np.array_equal(events[key], [[int(r[f"{k}{t}"]) for r in side] for side in rows]),
                      "refitted decisions")
            resampled[key] = op(a, b)
    return events, resampled, v, n


def strata(pairs):
    result = defaultdict(list)
    for i,p in enumerate(pairs.values()):
        for key in ("all", "product","batch","bin","code","camera","product.camera","product.batch"):
            level = "*" if key == "all" else "/".join(p[k] for k in key.split("."))
            result[key,level].append(i)
    return {k:np.array(v) for k,v in result.items()}


def summarize(arm, events, base, v, n, subsets, output):
    for (group, level), idx in subsets.items():
        row = dict(arm=arm, group=group, level=level, n=len(idx))
        d, c = (v-n)[:,idx], ((v+n)/2)[:,idx]
        row.update(D1=d[0].mean(), D2=d[1].mean(), D_abs=np.abs(d[1]-d[0]).mean(),
                   D_up=(d[1]>d[0]).sum(), C1=c[0].mean(), C2=c[1].mean(),
                   C_abs=np.abs(c[1]-c[0]).mean(),
                   auc1=auc(v[0,idx],n[0,idx]), auc2=auc(v[1,idx],n[1,idx]))
        for key, e in events.items():
            if group in ("bin","code") and (key.endswith("_fp") or key.startswith(("N_","H24vote_N_"))):
                continue
            use = idx[np.isfinite(e[0,idx])]
            if not len(use):
                continue
            x,y = e[:,use].astype(bool)
            if key in ("raw_hit","raw_fp","batch10_hit","batch10_fp","parent10_hit","parent10_fp",
                       "rank","V_type","V_location","N_type","N_location"):
                row[key+"_R1"], row[key+"_R2"] = x.sum(), y.sum()
                row[key+"_both"], row[key+"_any"] = (x & y).sum(), (x | y).sum()
                if key.endswith("location"):
                    row[key+"_n"] = len(use)
            if group not in ("all","product"):
                continue
            q = dict(arm=arm, product=level, event=key, **transitions(x,y))
            if key in base:
                check(np.isfinite(base[key][:,use]).all(), "comparison missing")
                a,b = base[key][:,use].astype(bool)
                for k, original, changed in (("R1",a,x),("R2",b,y),("both",a&b,x&y),("any",a|b,x|y)):
                    q[k+"_add"] = (changed & ~original).sum()
                    q[k+"_drop"] = (original & ~changed).sum()
            output["events"].append(q)
        output["strata"].append(row)


def centered(x, groups):
    centers = np.bincount(groups, weights=x)/np.bincount(groups)
    return x - centers[groups]


def geometry(arm, rows, pairs, events, v, n, groups, cameras, w, output):
    for role, side, margin, label in (("visible","v",v,"hit"),("normal","n",n,"fp")):
        shift = np.array([[p[role][s] for p in pairs.values()] for s in ("R1","R2")])
        geo = [r.get(side+"_geo") for r in rows[0]+rows[1]]
        if not all(geo):
            check(not any(geo), "partial selection data")
            continue
        a,b = np.split(np.array([z[1] for z in geo]), 2)
        cells = [z[0] for z in geo]
        size, = {len(s) for s in cells}
        retain = np.asarray([len(s & t)/size for s,t in zip(cells,cells[len(pairs):])])
        cov = np.array([[float(r["coverage"]) for r in z] for z in rows]) if side=="v" else None
        features = {"shift":shift[1]-shift[0], "concentration":b-a}
        if cov is not None:
            features["coverage"] = cov[1]-cov[0]
        measurements = {"score":margin[1]-margin[0]}
        for mode in ("raw","batch10","parent10"):
            key = mode+"_"+label
            if key not in events:
                continue
            x,y = events[key].astype(int)
            measurements[mode] = y-x
            near = shift.max(axis=0) <= 1
            for product in ["*"]+sorted({p["product"] for p in pairs.values()}):
                use = np.asarray([product in ("*", p["product"]) for p in pairs.values()])
                for label_near, mask in (("both_le1",near),("either_gt1",~near)):
                    idx = use & mask
                    if idx.any():
                        output["offset"].append(dict(arm=arm,side=side,policy=mode,product=product,
                            shift=label_near,retain=retain[idx].mean(),**transitions(x[idx],y[idx])))
            for tag, mask in (("00",~(x|y).astype(bool)), ("11",(x&y).astype(bool)),
                              ("01",x<y), ("10",x>y), ("all",np.ones(len(x),bool))):
                if not mask.any():
                    continue
                z = dict(arm=arm, side=side, policy=mode, alarms=tag, n=mask.sum(),
                         products=len(set(groups[mask])), size=size, retain=retain[mask].mean(),
                         shift1=shift[0,mask].mean(), shift2=shift[1,mask].mean(),
                         conc1=a[mask].mean(), conc2=b[mask].mean(),
                         shift_up=((features["shift"]>0)&mask).sum(),
                         shift_down=((features["shift"]<0)&mask).sum(),
                         margin_abs=np.abs(measurements["score"][mask]).mean())
                if cov is not None:
                    z.update(coverage1=cov[0,mask].mean(),coverage2=cov[1,mask].mean())
                output["geometry"].append(z)
        for i, (pid,p) in enumerate(pairs.items()):
            z = dict(arm=arm,pair_id=pid,product=p["product"],camera=p["camera"],batch=p["batch"],
                     side=side,view=p[role]["view_id"],code=p["code"] if side=="v" else "OK",
                     area=p[role]["area_bin"],mask_pixels=p[role]["mask_pixels"],
                     shift1=shift[0,i],shift2=shift[1,i],retain=retain[i],conc1=a[i],conc2=b[i],
                     m1=margin[0,i],m2=margin[1,i])
            for k,x in events.items():
                if k.endswith("_"+label) or k.startswith((side.upper()+"_", "H24vote_"+side.upper()+"_")):
                    z[k] = "".join(str(int(f)) for f in x[:,i]) if np.isfinite(x[0,i]) else ""
            for j in (1,2):
                z[f"tie{j}"] = rows[j-1][i][side.upper()+"_binary_tie"]
                if cov is not None:
                    z[f"coverage{j}"] = cov[j-1,i]
            output["trace"].append(z)
        # Correlations of R2-R1 changes after subtracting each product-camera mean.
        # Turnover has no sign, so pair it with absolute changes or flip indicators only.
        for feat, raw in dict(features,turnover=1-retain).items():
            dx = centered(raw, cameras)
            for key, value in measurements.items():
                dy = centered(abs(value) if feat == "turnover" else value, cameras)
                def sums(x):
                    return w @ np.bincount(groups, weights=x)
                den = np.sqrt(sums(dx*dx)*sums(dy*dy))
                if den[0] < 1e-10:
                    continue
                cor = np.divide(sums(dx*dy),den,out=np.full(len(w),np.nan),where=den>1e-10)
                lo,hi = np.nanquantile(cor[1:],[.025,.975])
                # The batch decision itself would change for each bootstrap draw.
                # Only report a point correlation here. Refitted CIs are in paired.csv.
                if key == "batch10":
                    lo,hi = None,None
                output["association"].append(dict(arm=arm,side=side,feature=feat,outcome=key,
                                                  r=cor[0],lo=lo,hi=hi,draws=0 if lo is None else np.isfinite(cor[1:]).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",required=True,type=Path)
    parser.add_argument("--parent",required=True,type=Path)
    parser.add_argument("--extra",action="append",nargs=2,type=Path,default=[])
    parser.add_argument("--draws",type=int,default=4000)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--tag",default="")
    args = parser.parse_args()
    dest = args.run/"summary/stability"
    if args.tag:
        check(args.tag.isidentifier(), "unsafe tag")
        dest /= args.tag
    hashes = {}
    pairs = load_cohort(args.run, hashes)
    lock = args.run/"config/preregistered.json"
    hashes[str(lock)] = digest(lock)
    core = json.loads(lock.read_bytes())["primary"]
    data, grid = data_sources(args.run, pairs, args.extra, hashes)
    check(all((arm,1) in data for arm in core), "primary arms")
    parent, _ = cases(args.parent/"summary/a2full", hashes)
    check(not (set(pairs) & {pid for a,pid in parent}), "parent overlap")
    prod,g = np.unique([p["product"] for p in pairs.values()], return_inverse=True)
    _, cameras = np.unique([(p["product"],p["camera"]) for p in pairs.values()], axis=0, return_inverse=True)
    batches = np.array([p["batch"] for p in pairs.values()])
    check(len(np.unique(cameras)) == 90 and np.all(np.bincount(cameras)==4), "camera balance")
    check(len(prod)==18 and all((np.bincount(g[batches==b])==10).all() for b in set(batches)), "products")
    w = np.random.default_rng(args.seed).multinomial(18, np.ones(18)/18, size=args.draws)
    w = np.vstack((np.ones((1,18),dtype=int),w))
    weights = w[:,g]
    subsets = strata(pairs)
    output = defaultdict(list)
    baseline = "q16.pool"
    base, estimates = {}, {}
    for arm in [baseline]+sorted({a for a,j in data}-{baseline}):
        rows = [data[arm,j] for j in (1,2)]
        donor = [r for (a,pid), r in parent.items() if a==arm]
        if arm in core:
            check(len(donor)==180, "parent missing")
        if arm != baseline:
            for j in (1,2):
                for source,target in zip(data[baseline,j],data[arm,j]):
                    check(all(source.get(k) == val for k,val in target.items()
                              if k.endswith("_truth") and val), "arm truth")
        events, resampled, v, n = events_for(arm,rows,grid,donor,g,batches,w,arm in core)
        if arm == baseline:
            base = events
        summarize(arm, events, base, v, n, subsets, output)
        geometry(arm,rows,pairs,events,v,n,g,cameras,w,output)
        for key,e in events.items():
            if key in base:
                check(np.array_equal(np.isnan(e),np.isnan(base[key])), "unaligned missing labels")
            check(np.array_equal(np.isnan(e[0]),np.isnan(e[1])), "unmatched questions")
            use = np.isfinite(e[0])
            if not use.any():
                continue
            x,y = e[:,use].astype(bool)
            mode = "either" if key.endswith("_fp") else "both"
            vals = resampled.get(key, (x|y if mode=="either" else x&y))
            ww = weights[:,use]
            series = (ww * vals).sum(1)/ww.sum(1)
            estimates[arm,key] = (series, mode, use.sum())
        for key, vals in (("D",v-n), ("C",(v+n)/2)):
            change = vals[1]-vals[0]
            for tag, value in (("delta",change),("abs",abs(change)),("mean",vals.mean(0))):
                estimates[arm,key+"_"+tag] = (weights @ value / len(g), "mean", len(g))
        for label, group in (("camera", cameras), ("product", g)):
            for j in range(2):
                au = np.array([auc(v[j,group==k],n[j,group==k]) for k in range(group.max()+1)])
                estimates[arm,f"{label}_auc_R{j+1}"] = (weights @ au[group] / len(g), "mean", len(g))
    for (arm,key), (series,mode,n) in estimates.items():
        for ref in (baseline, "k24.avg64", "late24.avg64"):
            if (ref,key) not in estimates:
                continue
            other,_,m = estimates[ref,key]
            check(m==n, "reference denominator")
            delta = series-other
            lo,hi = np.quantile(delta[1:], [.025,.975])
            output["paired"].append(dict(arm=arm,reference=ref,event=key,rule=mode,n=n,
                                         value=series[0],delta=delta[0],lo=lo,hi=hi))
    dest.mkdir(parents=True, exist_ok=True)
    for name, records in output.items():
        with (dest/f"{name}.csv").open("w",newline="") as f:
            fields = list(dict.fromkeys(k for row in records for k in row))
            writer = csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
    command = shlex.join([sys.executable,"-B","-m","e002.inc_stability",*sys.argv[1:]])
    audit = dict(command=command,command_sha256=hashlib.sha256(command.encode()).hexdigest(),
                 cwd=os.getcwd(),source=digest(__file__),inputs=hashes,numpy=np.__version__,
                 outputs={name:digest(dest/f"{name}.csv") for name in output},draws=args.draws,seed=args.seed,
                 unit="18 products resampled together across arms, batches and supports. Batch refit, parent fixed.",
                 events="R1/R2 positive alarm for hit/fp. Other events denote correctness. Add/drop versus q16.pool.",
                 geometry="R2 minus R1. Shift is max absolute global translation in cells. "
                          "Concentration is occupied fraction among four neighbors. Retain is common cells / budget.",
                 association="Centered by product-camera. Turnover uses absolute changes. Undefined correlations omitted.",
                 limitations="Same products and fixed two supports. No causal or new-support inference. "
                             "Geometry for native binary only. H24vote is diagnostic gated by the native choice score.")
    (dest/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(dest,digest(dest/"audit.json"))


if __name__ == "__main__":
    main()
