"""F3. CPU-only alarm scores from accepted native and inc_direct/cases.csv files.

Use --data X/dataset/data --parent-data P/data --cases X/summary/.../cases.csv ...
--parent R/summary/context/cases.csv R/summary/direct/cases.csv --out NEW.
No logits, labels or thresholds are changed in any source file.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shlex
import sys

import numpy as np


FEATURE = "qwen.h16.4"
SAME = "qwen.h24.4"
ROWS = {"late24.pool": 40, "late24.avg64": 88, "k24.avg64": 88, "q16.pool": 88, "q16.full": 648,
        "late4.pool": 20, "core12.pool": 28, "full.full": 1152}
DEFAULT = tuple(ROWS)[:5]
TARGETS = (10, 5)
METHODS = ("m", "z", "rank", "shuffle")
PRIOR = {
    "scope": "X exposed exploratory screen. No independent confirmation on X.",
    "selection": "H16 top4 mean plus late24.pool margin. No fitted weight.",
    "explored": [
        "Local H8/16/24/32, merger and IQR top 1,4,24. Screen included global negative scaling,"
        " addition, subtraction of half the standardized score and alternative native margins.",
        "Fold z and rank sums included H8.4, H16.4, H16.24, H24.24 and three margin arms.",
        "Visual quartile gates choosing short vs DIV, q16, q24 or longer reference also inspected."
    ],
    "late24.pool_by_batch": {
        "R1": {"m10": [190,40], "z10": [201,42], "m5": [149,20], "z5": [172,19]},
        "R2": {"m10": [169,41], "z10": [201,42], "m5": [148,19], "z5": [160,19]}},
    "counterexample": "X R1 q16.full at 5 percent fell from 187/19 to 169/20 with z."
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path, hashes):
    raw = path.read_bytes()
    key = str(path.resolve())
    value = sha(raw)
    require(hashes.setdefault(key, value) == value, f"input changed: {path}")
    return raw


def cohort(folder, hashes, parent=False):
    lock = read(folder/"MANIFEST.sha256", hashes)
    known = {name: h for h, name in (s.split() for s in lock.decode().splitlines())}
    def entries(name):
        raw = read(folder/name, hashes)
        require(sha(raw) == known[name], f"manifest mismatch {name}")
        return [json.loads(s) for s in raw.splitlines()]
    items = entries("items.jsonl")
    views = {r["view_id"]: r for r in items}
    require(len(views) == len(items), "duplicate item")
    pairs, groups = {}, set()
    for p in entries("pairs.jsonl"):
        pid = p["pair_id"]
        require(pid not in pairs, "duplicate pair")
        for role in ("normal", "visible"):
            r = p[role]
            i = views[r["view_id"]]
            require(i["pair_id"] == pid and i["role"] == role and i["product"] == p["product"]
                    and i["camera"] == p["camera"] and i["group_id"] == r["group_id"]
                    and r["group_id"] not in groups, f"bad pair {pid}")
            groups.add(r["group_id"])
        p["batch"] = "P" if parent else p["batch"]
        p["bin"] = p["visible"]["area_bin"]
        p["code"] = views[p["visible"]["view_id"]]["defect_code"]
        pairs[pid] = p
    require(len(groups) == len(items) and len({p["product"] for p in pairs.values()}) == 18, "cohort")
    return pairs, groups, sha(lock)


def tables(paths, pairs, manifest, arms, hashes):
    # Normalize supports only after joining each accepted table to its own manifest.
    out, duplicates = defaultdict(dict), Counter()
    for path in paths:
        meta = json.loads(read(path.with_name("audit.json"), hashes))
        data = read(path, hashes)
        expected = meta.get("sha", meta.get("tables", {})).get(path.name)
        require(sha(data) == expected and meta["manifest"] == manifest, f"unverified input {path}")
        seen = set()
        for r in csv.DictReader(data.decode().splitlines()):
            name = r["arm"]
            a = name.removesuffix(".r2")
            if a not in arms and a not in (FEATURE,SAME):
                continue
            sup = "R2" if name.endswith(".r2") else "R1"
            pid = r["pair_id"]
            p = pairs[pid]
            require((name,pid) not in seen and p["support"][sup] and
                    all(r[k] == p[k] for k in ("product","camera","bin")) and
                    r.get("code",p["code"]) == p["code"], f"invalid row {name} {pid}")
            seen.add((name,pid))
            if a in (FEATURE,SAME):
                require(meta["support"] == sup, "feature support mismatch")
            if not r["v"] or not r["n"]:
                continue
            values = float(r["v"]), float(r["n"])
            require(np.isfinite(values).all(), "nonfinite scores")
            if "D" in r:
                require(values[0]-values[1] == float(r["D"]), "margin sign or order")
            target = out[sup,a]
            if pid in target:
                require(values == target[pid], f"conflicting runs {name} {pid}")
                duplicates[name] += 1
            target[pid] = values
    return out, dict(duplicates)


def shuffled(pairs):
    """Rotate whole pairs, order the two views by opaque hash independently per pair.

    This excludes the opposite paired object, never stratifies by truth and
    conserves donor counts. The held-out donor is never used for fitting.
    """
    def key(s):
        return sha(("42/e002-f3/"+s).encode())
    strata = defaultdict(list)
    for pid,p in pairs.items():
        strata[p["batch"],p["product"],p["camera"]].append(pid)
    result = {}
    for ids in strata.values():
        if len(ids) < 2:
            continue
        ids.sort(key=key)
        def order(pid):
            return sorted((0,1),key=lambda k:key(pairs[pid][("visible","normal")[k]]["view_id"]))
        for pid, donor in zip(ids,ids[1:]+ids[:1]):
            result[pid] = (donor, order(pid)[0] != order(donor)[0])
    return result


def transform(train, method):
    """Training rows are paired normal scores (margin, H16.4) in the 17 donor products."""
    if method == "m":
        return lambda x: x[...,0]
    if method == "pure":
        return lambda x: x[...,1]
    if method == "rank":
        cols = np.sort(train,axis=0).T
        return lambda x: sum(np.searchsorted(col,x[...,i],side="left") for i,col in enumerate(cols))
    require(method in ("z","shuffle"), method)
    mean, scale = train.mean(axis=0), train.std(axis=0)
    if (scale == 0).any():
        return None
    return lambda x: ((x-mean)/scale).sum(axis=-1)


def cutoff(scores, target):
    return float(np.sort(scores)[-1-len(scores)*target//100])


def array_for(ids, m, d):
    # Per pair, [visible, normal] x [native margin, deviation].
    return np.array([[m.get(pid,(np.nan,np.nan)),d.get(pid,(np.nan,np.nan))] for pid in ids]).transpose(0,2,1)


def available(method, ids, m, d):
    return [pid for pid in ids if (method == "pure" or pid in m) and (method == "m" or pid in d)]


def evaluate(pairs, parent, data, prior, arms, supports, feature=FEATURE):
    donors = shuffled(pairs)
    batches = defaultdict(list)
    for pid,p in sorted(pairs.items()):
        batches[p["batch"]].append(pid)
    products = sorted({p["product"] for p in pairs.values()})
    rows, folds = [], []
    for support in supports:
        d = data.get((support,feature), {})
        for arm in (feature,*arms):
            m = data.get((support,arm),{}) if arm != feature else {}
            for policy in ("batch","parent"):
                ref, source, ref_support = (pairs,data,support) if policy == "batch" else (parent,prior,"R1")
                rm = source.get((ref_support,arm),{}) if arm != feature else {}
                rd = source.get((ref_support,feature),{})
                for batch, ids in batches.items():
                    pool = ids if policy == "batch" else sorted(parent)
                    for product in products:
                        held = [i for i in ids if pairs[i]["product"] == product]
                        if not held:
                            continue
                        others = [i for i in pool if ref[i]["product"] != product]
                        methods = METHODS + (("shuffle_refit",) if policy=="batch" else ())
                        for method in (("pure",) if arm == feature else methods):
                            fit = available(method,others,rm,rd)
                            nprod = len({ref[i]["product"] for i in fit})
                            valid = available(method,held,m,d)
                            matched = [i for i in valid if i in d and i in donors and donors[i][0] in d]
                            context = dict(support=support,feature=feature,arm=arm,method=method,policy=policy,
                                           batch=batch,product=product)
                            fold = dict(**context,ref_support=ref_support,n_fit=len(fit),n_pool=len(others),
                                        n_donor_products=nprod,n_held=len(held),n_input=len(valid),
                                        n_matched=len(matched),fit_sha=sha("\n".join(fit).encode()))
                            folds.append(fold)
                            status = "missing_calibration_products" if nprod != 17 else ""
                            if not status:
                                train = array_for(fit,rm,rd)[:,1,:]
                                fn = transform(train, "z" if method=="shuffle_refit" else method)
                                if fn is None:
                                    status = "zero_normal_sd"
                                else:
                                    for k,t in zip(("m","d"),train.T):
                                        if np.isfinite(t).all():
                                            fold[k+"_mean"],fold[k+"_sd"] = float(t.mean()),float(t.std())
                                    calibration = train
                                    if method == "shuffle_refit":
                                        # Same z moments, refit only the gate on other-product
                                        # normal recipients. Blind donors can be abnormal.
                                        subset = [i for i in fit if i in donors and donors[i][0] in d]
                                        fold["n_refit"] = len(subset)
                                        if len({ref[i]["product"] for i in subset}) != 17:
                                            status = "missing_refit_products"
                                        else:
                                            calibration = np.array([(m[i][1],d[donors[i][0]][int(not donors[i][1])])
                                                                    for i in subset])
                                    if not status:
                                        for target in TARGETS:
                                            fold["t"+str(target)] = cutoff(fn(calibration),target)
                            fold["status"] = status or ("partial_fit" if len(fit)<len(others) else "ok")
                            x = array_for(held,m,d)
                            if method.startswith("shuffle"):
                                for j,pid in enumerate(held):
                                    if pid in matched:
                                        src,swap = donors[pid]
                                        x[j,:,1] = d[src][::-1] if swap else d[src]
                                    else:
                                        x[j,:,1] = np.nan
                            val = None if status else fn(x)
                            for j,pid in enumerate(held):
                                p = pairs[pid]
                                why = []
                                if method != "pure" and pid not in m:
                                    why.append("missing_margin")
                                if method != "m" and pid not in d:
                                    why.append("missing_strength")
                                if method.startswith("shuffle") and pid not in matched:
                                    why.append("no_eligible_donor")
                                if status:
                                    why.append(status)
                                z = dict(**context,pair_id=pid,camera=p["camera"],bin=p["bin"],code=p["code"],
                                         support_view=p["support"][support],
                                         rows=ROWS.get(arm,0 if arm==feature else None),
                                         matched=int(pid in matched),status="|".join(why) or "ok")
                                rows.append(z)
                                if method.startswith("shuffle") and pid in matched:
                                    z["donor_pair"],swap = donors[pid]
                                    z["donor_swap"] = int(swap)
                                for key,pair in (("margin",m.get(pid)),("strength",d.get(pid))):
                                    if pair is not None:
                                        z[key+"_v"],z[key+"_n"] = pair
                                if why:
                                    continue
                                z["v"], z["n"] = map(float,val[j])
                                for target in TARGETS:
                                    k = str(target)
                                    z["t"+k] = t = fold["t"+k]
                                    z["hit"+k],z["fp"+k] = int(z["v"]>t),int(z["n"]>t)
    return rows, folds


def auc(group):
    v,n = np.array([(r["v"],r["n"]) for r in group]).T
    return np.mean((v[:,None]>n)+.5*(v[:,None]==n))


def summarize(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["support"],r["feature"],r["arm"],r["method"],r["policy"]].append(r)
    main, strata = [], []
    for (support,feature,arm,method,policy), entries in by.items():
        native = {r["pair_id"]:r for r in by.get((support,feature,arm,"m",policy),()) if r["status"]=="ok"}
        zref = {r["pair_id"]:r for r in by.get((support,feature,arm,"z",policy),()) if r["status"]=="ok"}
        groups = defaultdict(list)
        for r in entries:
            groups["all","*"].append(r)
            for field in ("product","camera","batch","bin","code"):
                groups[field,r[field]].append(r)
            groups["defect","QS" if r["code"]=="QS" else "other"].append(r)
            if r["matched"]:
                groups["matched","yes"].append(r)
        for (axis,level), allrows in groups.items():
            keep = [r for r in allrows if r["status"]=="ok"]
            out = dict(support=support,arm=arm,method=method,policy=policy,feature=feature,axis=axis,level=level,
                       n_expected=len(allrows),n=len(keep),missing=len(allrows)-len(keep),
                       matched=sum(r["matched"] for r in keep))
            (main if axis=="all" else strata).append(out)
            if not keep:
                continue
            out.update(wins=sum(r["v"]>r["n"] for r in keep),ties=sum(r["v"]==r["n"] for r in keep))
            by_product = defaultdict(list)
            by_batch = defaultdict(list)
            for r in keep:
                by_product[r["product"]].append(r)
                by_batch[r["product"],r["batch"]].append(r)
            out.update(products=len(by_product),within_auc=float(np.mean([auc(g) for g in by_product.values()])),
                       batch_product_auc=float(np.mean([auc(g) for g in by_batch.values()])))
            # Defect type and size describe the visible side only.
            events = ("hit",) if axis in ("bin","code","defect") else ("hit","fp")
            for target in TARGETS:
                for event in events:
                    k = event+str(target)
                    out[k] = sum(r[k] for r in keep)
                    for tag,ref in (("m",native),("z",zref)):
                        paired = [(r[k],ref[r["pair_id"]][k]) for r in keep if r["pair_id"] in ref]
                        out["vs_"+tag+"_n"] = len(paired)
                        if paired:
                            out[k+"_add_vs_"+tag] = sum(x>y for x,y in paired)
                            out[k+"_drop_vs_"+tag] = sum(x<y for x,y in paired)
    return main,strata


def run(args):
    hashes = {}
    pairs,groups,manifest = cohort(args.data,hashes)
    parent,old_groups,old_manifest = cohort(args.parent_data,hashes,True)
    require(groups.isdisjoint(old_groups) and pairs.keys().isdisjoint(parent), "parent overlap")
    require({p["product"] for p in pairs.values()} == {p["product"] for p in parent.values()},
            "parent product mismatch")
    ref_ids = {}
    for p in [*parent.values(),*pairs.values()]:
        key = p["product"],p["camera"]
        require(ref_ids.setdefault(key,p["support"]) == p["support"], "support reassignment")
    arms = tuple(dict.fromkeys((*DEFAULT,*args.extra)))
    require(FEATURE not in arms and SAME not in arms and not any(a.endswith(".r2") for a in arms), "use unsuffixed arm IDs")
    data,dup = tables(args.cases,pairs,manifest,arms,hashes)
    prior,old_dup = tables(args.parent,parent,old_manifest,arms,hashes)
    rows,folds = evaluate(pairs,parent,data,prior,arms,("R1","R2"))
    same,controls = evaluate(pairs,parent,data,prior,["late24.pool"],("R1","R2"),SAME)
    rows.extend(same)
    folds.extend(controls)
    main,strata = summarize(rows)
    if args.check_x:
        require(manifest == "b6bcb14f8cca54be59ebecdb64ce914bf377cbe2de8ae68b2a25d7ad5f10283e", "not X")
        for sup, expected in PRIOR["late24.pool_by_batch"].items():
            for key, values in expected.items():
                method, target = key[0], key[1:]
                row, = [r for r in main if r["support"] == sup and r["arm"] == "late24.pool"
                        and r["feature"] == FEATURE and r["policy"] == "batch" and r["method"] == method]
                require(row["n"] == 360 and [row["hit"+target],row["fp"+target]] == values,
                        f"exploration mismatch {sup} {key}")
    outputs = {}
    args.out.mkdir(parents=True,exist_ok=False)
    for name,records in (("cases",rows),("folds",folds),("main",main),("strata",strata)):
        path = args.out/(name+".csv")
        with path.open("x",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in records for k in r)))
            writer.writeheader()
            writer.writerows(records)
        outputs[path.name] = sha(path.read_bytes())
    report = dict(command=shlex.join([sys.executable,"-B","-m","e002.inc_fuse",*sys.argv[1:]]),
                  cwd=str(Path.cwd()),module=sha(Path(__file__).read_bytes()),numpy=np.__version__,
                  inputs=hashes,sha=outputs,checked_x=args.check_x,duplicate_identical_scores=dict(current=dup,parent=old_dup),
                  arms=arms,feature=FEATURE,targets=TARGETS,prior_exposure=PRIOR,pairs=len(pairs),
                  batches=dict(Counter(p["batch"] for p in pairs.values())),
                  status=dict(Counter(r["status"] for r in rows)),
                  calibration="Batch-specific or P R1 frozen, normal only, other 17 products."
                  " Strict > descending score at zero-based floor(n*target/100). Partial fits flagged in folds.",
                  scores="Pure H16 top4 or H24 top4 control mean, native m, equal sum of donor z (ddof=0),"
                  " sum of counts of strictly smaller donor normal scores. Score only, no generated answers."
                  " Full Qwen tower plus H16 local matching. Rows count LLM visual inputs.",
                  shuffle="Diagnostic only. Within batch/product/camera rotate pairs by hash and hash-order views."
                  " Keep original z calibration. No label stratification. Compare on matched subset."
                  " shuffle_refit only recalibrates the threshold on the other 17 products after blind swapping."
                  " Swapped positives can alter the false positive rate. This is not a deployed score.",
                  resampling="Align by support, batch, product, pair_id. Resample products jointly across all arms."
                  " For batch refits recompute moments, ranks and thresholds from margin_n and strength_n."
                  " P gate fixed. Within AUC pools batches by product. batch_product_auc averages separate cells.")
    (args.out/"audit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(args.out,report["batches"],report["status"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("data","parent-data","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    for arg in ("cases","parent"):
        p.add_argument("--"+arg,nargs="+",type=Path,required=True)
    p.add_argument("--extra",nargs="*",default=[],help="additional native arm IDs without .r2")
    p.add_argument("--check-x",action="store_true",help="require frozen X manifest and prior 40-row readouts")
    run(p.parse_args())


if __name__ == "__main__":
    main()
