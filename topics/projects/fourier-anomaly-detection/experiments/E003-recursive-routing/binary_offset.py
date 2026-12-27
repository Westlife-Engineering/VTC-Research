"""G08. Additive shifts and score quantization for registered binary gates on A."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import os
from pathlib import Path
import sys

import numpy as np

import match_gate as m
import offsets as o
import paired as p
from paired import check

MODES = ("raw","quantized")
SCALE = 2**14
NEAR = 1.e-5


def quantize(x, mode):
    check(mode in MODES, "unknown diagnostic")
    return np.rint(x*SCALE)/SCALE if mode == "quantized" else x


def design(comparisons, registered):
    m.design(comparisons)
    check(all(c in registered and c["ref"] == c["low"] for c in comparisons),
          "expected a subset of M07 with the low action as reference")


def shifts(high_c, low_c, group_ids, wc):
    """One column of offsets.fit: sufficient statistics of high minus low only."""
    _, inverse, sizes = np.unique(group_ids, return_inverse=True, return_counts=True)
    check(len(sizes) >= 2, "at least two independent calibration groups required")
    diff = (high_c-low_c)[:, None]
    totals = wc.sum(axis=1)
    check(len(group_ids) == wc.shape[1] == len(diff) and np.all(totals > 0),
          "invalid calibration draw")
    grouped = np.zeros((len(sizes), 1))
    np.add.at(grouped, inverse, diff)
    sums = wc @ diff
    stats = sums, totals, grouped[inverse], sizes[inverse]
    return sums[:,0]/totals, o.crossfit(stats, wc, np.zeros(len(diff), int))


def matrix_quantiles(scores, wc):
    # scores differ between bootstrap replicates. Sort bounded blocks of rows.
    return np.concatenate([o.row_quantiles(scores[j:j+128], wc[j:j+128])
                           for j in range(0, len(wc), 128)])


def infer(x, c, group_ids, wc, mode):
    """The parent is low even where the observed gate selected high."""
    h, hi, lo = x
    hc, hic, loc = c
    hi, lo, hic, loc = (quantize(s,mode) for s in (hi,lo,hic,loc))
    actual, actual_c = np.where(h,hi,lo), np.where(hc,hic,loc)
    shift, loo = shifts(hic,loc,group_ids,wc)
    delta = h*shift[:,None]
    # Even if H=0, absent independent donors leave the fitted threshold undefined.
    loo *= hc
    thresholds = [p.thresholds(loc,wc),p.thresholds(actual_c,wc)]
    cal_point = [loc, actual_c]
    for raw, sign in ((loc,1),(actual_c,-1)):
        synthetic = quantize(raw+sign*loo,mode)
        thresholds.append(matrix_quantiles(synthetic,wc))
        cal_point.append(synthetic[0].copy())
        del synthetic
    cuts = np.stack([thresholds,[thresholds[0]]*4])
    check(np.isfinite(cuts[:,:,0]).all(), "undefined observed threshold")
    scores = (lo, actual, quantize(lo+delta,mode), quantize(actual-delta,mode))
    calls = np.stack([s > cuts[:,j,:,None] for j,s in enumerate(scores)], axis=1)
    check(np.all(calls[1,:,:,~h] == calls[1,0,:,~h][:,None,:]),
          "low-gate score changed at fixed threshold")
    return dict(calls=calls,cuts=cuts,shift=shift,high=h,cal_high=hc,
                cal=np.array(cal_point), evaluation=np.array([s if s.ndim==1 else s[0] for s in scores]))


def transitions(rows, h, observed):
    out = {}
    for name, active in (("all", np.ones(len(rows),bool)), ("H",h), ("L",~h)):
        part = [r for r,keep in zip(rows,active) if keep]
        # offsets.transitions uses source != destination only for detecting an actual switch.
        result = dict(src=np.zeros(len(part),int), dst=h[active], calls=observed[:,:,:,active])
        out[name] = o.transitions(part,result)
    return out


def evidence(rows, w, z, flips):
    counts = {}
    h = z["high"]
    for endpoint, mask in zip(o.ENDPOINTS, m.indicators(rows).T.astype(bool)):
        subset = w[:,mask]
        hits = (z["calls"][:,:,:,mask]*subset).sum(axis=-1,dtype=float)
        if mask.any():
            hits[~np.isfinite(z["cuts"])] = np.nan
        support = p.endpoint_support(rows,mask)
        counts[endpoint] = dict(n=subset.sum(axis=1),hits=hits,
                                flips=flips[:,:,mask].sum(axis=-1),groups=support["groups"])
    return counts, transitions(rows,h,z["calls"][:,:,:1])


def summarize(ds, spec, parts, product=None):
    result = []
    for mode in MODES:
        combined = defaultdict(Counter)
        for entry in parts:
            for route, table in entry[mode][1].items():
                for key, values in table.items():
                    combined[(route,*key)].update(values)
        for t, policy in enumerate(o.POLICIES):
            for v, variant in enumerate(o.VARIANTS[1:],1):
                row = dict(dataset=ds, candidate=spec["gate"],reference=spec["low"],
                           gate=spec["gate"],high=spec["high"],low=spec["low"],mode=mode,
                           threshold=policy,variant=variant,transitions={},by_gate={"L":{},"H":{}},
                           gap_to_real={},quantization_gap={},quantization_flips={},groups={})
                if product is not None:
                    row["product"] = product
                for key in o.ENDPOINTS:
                    values = [entry[mode][0][key] for entry in parts]
                    n = sum(x["n"] for x in values)
                    hits = sum(x["hits"][t] for x in values)
                    row[key] = p.interval(100*p.divide(hits[v]-hits[0],n))
                    row["gap_to_real"][key] = p.interval(100*p.divide(hits[v]-hits[1],n))
                    if mode == "quantized":
                        raw = sum(entry["raw"][0][key]["hits"][t] for entry in parts)
                        diff = hits[v]-hits[0]-(raw[v]-raw[0])
                        row["quantization_gap"][key] = p.interval(100*p.divide(diff,n))
                    flips = sum(x["flips"][t] for x in values)
                    row["quantization_flips"][key] = dict(parent=int(flips[0]),variant=int(flips[v]))
                    row["groups"][key] = sum(x["groups"] for x in values)
                    for route in ("all","L","H"):
                        table = row["transitions"] if route=="all" else row["by_gate"][route]
                        table[key] = dict(combined[route,policy,variant,key]) or dict(images=0)
                    moves = row["transitions"][key]
                    if n[0]:
                        net = moves["rescued"]-moves["lost"]
                        check(net*(1 if key!="fpr" else -1) == hits[v,0]-hits[0,0],
                              "transition totals disagree")
                        check(moves["images"] == n[0] == sum(x[key]["images"] for x in row["by_gate"].values()),
                              "incorrect gate counts")
                result.append(row)
    return result


def ties(ds, prod, spec, mode, z, labels):
    for t, policy in enumerate(o.POLICIES):
        for v, name in enumerate(o.VARIANTS):
            cut = z["cuts"][t,v,0]
            for role, scores, h in (("calibration",z["cal"][v],z["cal_high"]),
                                    ("A",z["evaluation"][v],z["high"])):
                equal = scores == cut
                near = np.abs(scores-cut) <= NEAR
                record = dict(dataset=ds, product=prod, gate=spec["gate"], mode=mode,
                              threshold=policy, variant=name, cut=float(cut), role=role,
                              images=len(scores), exact=int(equal.sum()), near=int(near.sum()),
                              near_not_equal=int((near & ~equal).sum()),
                              high_exact=int((equal & h).sum()), high_near=int((near & h).sum()))
                for cls in ("normal","tiny","other"):
                    mask = labels==cls if role=="A" else np.full(len(scores),cls=="normal")
                    record[cls+"_images"] = int(mask.sum())
                    record[cls+"_exact"] = int((equal & mask).sum())
                    record[cls+"_near"] = int((near & mask).sum())
                yield record


def analyze(ids, data, comparisons, stop=lambda:None):
    rng, cal_rng = map(np.random.default_rng,np.random.SeedSequence(p.SEED).spawn(2))
    groups = p.bucket(sorted(ids.values(), key=lambda r:r["id"]),lambda r:(*p.product(r),r["role"]))
    check({k[:2] for k in groups if k[2]=="A"} == {k[:2] for k in groups if k[2]=="calibration"},
          "product coverage differs")
    summary = dict(split="A",diagnostic=True,seed=p.SEED,resamples=p.REPS,
                   design=comparisons,scale=SCALE,near=NEAR,comparisons=[])
    products, table = [], []
    for ds in sorted({k[0] for k in groups}):
        pooled = defaultdict(list)
        for dataset, prod, role in sorted(groups):
            if role != "A" or ds != dataset:
                continue
            rows, cal = groups[ds,prod,"A"],groups[ds,prod,"calibration"]
            labels = np.array([p.label(r) for r in rows])
            gids = [r["group_id"] for r in cal]
            w = p.weights(rows,rng)[0][:p.BASE].copy()
            wc = p.weights(cal,cal_rng)[0][:p.BASE].copy()
            detail = dict(dataset=ds,product=prod,calibration=len(cal),calibration_groups=len(set(gids)),
                          comparisons=[],fits=[])
            for spec in comparisons:
                stop()
                x,c = (m.gate_inputs(data,spec,part)[:3] for part in (rows,cal))
                z = {mode:infer(x,c,gids,wc,mode) for mode in MODES}
                flips = z["raw"]["calls"][:,:,0] != z["quantized"]["calls"][:,:,0]
                parts = {}
                for mode, result in z.items():
                    parts[mode] = evidence(rows,w,result,flips)
                    detail["fits"].append(dict(gate=spec["gate"],mode=mode,
                         shift=p.interval(result["shift"]),calibration_high=int(c[0].sum()),
                         cuts={name:p.interval(t) for name,t in zip(o.VARIANTS,result["cuts"][0])}))
                    table.extend(ties(ds,prod,spec,mode,result,labels))
                detail["comparisons"].extend(summarize(ds,spec,[parts],prod))
                pooled[spec["gate"]].append(parts)
            products.append(detail)
        for spec in comparisons:
            summary["comparisons"].extend(summarize(ds,spec,pooled[spec["gate"]]))
    return summary,dict(products=products),table


def save(out, summary, details, table, audit):
    out.mkdir()
    p.write(out/"summary.json",summary)
    p.write(out/"details.json",details)
    with (out/"ties.csv").open("x",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    audit["outputs"] = [p.digest(out/k) for k in ("summary.json","details.json","ties.csv")]
    p.write(out/"audit.json",audit)


def main(path):
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="", "CPU-only entry")
    from study import get, info, manifest, check_stop, sha, E
    state = get(path)
    cfg = state["config"]
    check(cfg["program"]=="binary_offset.py" and cfg["pred"]==cfg["parents"]==["R01","G06","G07"]
          and cfg["samples"]==["A","calibration"] and cfg["seed"]==p.SEED,"wrong sources")
    pinned = "configs/M07.json"
    check(state["code"][pinned]==sha(E/pinned),"M07 changed")
    comps = cfg["comparisons"]
    design(comps,get(E/pinned)["comparisons"])
    paths = [manifest(key) for key in cfg["samples"]]
    check({x.stem:sha(x) for x in paths}==state["samples"],"manifest drift")
    ids = p.manifests(*paths)
    sources = {}
    for tag in cfg["pred"]:
        check_stop()
        root,frozen,status,files = info(tag)
        check(root.name in state["parents"] and status["receipt"]==state["receipts"][tag]
              and frozen["samples"]==state["samples"] and files
              and all(Path(f).name=="predictions.jsonl" for f in files),"unverified source")
        src = frozen["config"]
        if tag=="R01":
            check(src["model"]==m.MODEL and src["size"]==672 and src["k"]==192 and src["backend"]=="sdpa"
                  and src["dtype"]=="BF16" and not src["tf32"]
                  and src["readout"]=="all; FP32 log_softmax Yes 9454 - No 2753","protocol drift")
        else:
            check(src["program"]=={"G06":"binary_gate.py","G07":"switches.py"}[tag]
                  and frozen["receipts"]["R01"]==state["receipts"]["R01"],"wrong gate parent")
        sources[tag] = files
    data, audit = m.load_values(ids,sources,comps)
    for spec in comps:
        gate = spec["gate"]
        check(audit["owners"][gate]==("G06" if gate.startswith("b6_") else "G07"),"wrong gate source")
    audit.update(config_hash=state["config_hash"],receipts=state["receipts"],code=state["code"],
                 samples=state["samples"],inputs={t:[p.digest(f) for f in files] for t,files in sources.items()})
    save(Path(path).parent/"out",*analyze(ids,data,comps,check_stop),audit)
    print("verified",audit["checks"],"binary readouts for",len(comps),"gates")


if __name__=="__main__":
    main(sys.argv[1])
