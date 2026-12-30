"""J5/J7 camera contrasts on the two locked X batches. CPU only.

batch_* fits each arm's own gate. control_* fits the same-camera control
once per draw, batch and held-out product, then applies it to all variants
in the block. Neither policy uses the pooled gate columns of cases.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from .config import digest
from .inc_parent import auc, emit
from .inc_stats import bootstrap
from .runlog import write_json

SPLITS = {
    "expand_1": "b681f8653b3915f0e7ed03b263b8e84ca9a7c2f17947def4b89bfee9c08945d6",
    "expand_2": "a7cef2cc1d762fca8bb67c26c3d3bd58024f6903a3703666203cd84dd7964230",
}
MODELS = ("ad", "qwen")
MARGINS = ("mN", "mV", "D", "C")
TARGETS = (10, 5)
DRAWS, SEED = 4000, 42


def check(ok, message):
    if not ok:
        raise ValueError(message)


def design(study):
    """Map cells to control and return explicit coefficients (always signed)."""
    if study == "J5":
        return {"00":"00", "01":"00", "10":"10", "11":"10", "r1":"00"}, {
            "01-00": {"01":1, "00":-1}, "11-10": {"11":1, "10":-1},
            "r1-00": {"r1":1, "00":-1}, "00-01-10+11": {"00":1, "01":-1, "10":-1, "11":1}}
    check(study == "J7", "unknown study")
    controls, effects = {}, {}
    for x, y in product(("ab", "cd"), repeat=2):
        # Order is matched, read mismatch, selection mismatch, both mismatch.
        cells = [a+b for a,b in product(x,y)]
        controls.update(dict.fromkeys(cells,cells[0]))
        for name, values in (("select",(.5,.5,-.5,-.5)), ("read",(.5,-.5,.5,-.5)),
                             ("interaction",(1,-1,-1,1)), ("both",(1,0,0,-1))):
            for label, mult in ((cells[0],1), ("all",.25),
                                ("same" if x==y else "cross",.5), ("same-cross",.5 if x==y else -.5)):
                effects.setdefault(label+"."+name, {}).update({c:v*mult for c,v in zip(cells,values)})
    return controls, effects


def load_inputs(paths, config, cells):
    batches, data, proof = {}, defaultdict(dict), {}
    for label, sha in SPLITS.items():
        path = config / (label+".json")
        check(digest(path)==sha, "split hash mismatch")
        proof[str(path)] = sha
        ids = json.loads(path.read_bytes())
        check(len(set(ids))==len(ids)==180 and not set(ids)&batches.keys(), "overlapping split")
        batches.update(dict.fromkeys(ids,label))
    for path in paths:
        audit = path.with_name("audit.json")
        proof[str(audit)] = digest(audit)
        meta = json.loads(audit.read_bytes())
        proof[str(path)] = digest(path)
        check(meta["sha"][path.name]==proof[str(path)], "cases hash mismatch")
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                arm, pid = row["arm"], row["pair_id"]
                check(pid in batches and pid not in data[arm], "unknown/duplicate case")
                check(row.get("batch",batches[pid])==batches[pid], "batch mismatch")
                data[arm][pid] = row
    check(set(data)=={m+"."+c for m in MODELS for c in cells}, "arm set")
    ids = sorted(batches)
    first = next(iter(data.values()))
    for arm, group in data.items():
        check(group.keys()==batches.keys(), "incomplete "+arm)
        for i, row in group.items():
            check(all(row.get(k)==first[i].get(k) for k in ("product","camera","bin","code")), "cohort drift")
            for side, truth in (("N","No"), ("V","Yes")):
                key = side+"_binary"
                pred = row[key+"_pred"]
                check(row.get(key+"_truth",truth)==truth and pred in ("Yes","No",""), "binary labels")
                if key in row:
                    check(int(row[key])==int(pred==truth), "binary correctness")
    names, g = np.unique([first[i]["product"] for i in ids], return_inverse=True)
    cam = np.array([first[i]["camera"] for i in ids])
    batch = np.array([batches[i] for i in ids])
    check(len(names)==18 and Counter(zip(g,batch,cam))==
          Counter({k:2 for k in product(range(18),SPLITS,["C1","C2","C3","C4","C5"])}), "unbalanced X")
    return data, ids, g, batch, cam, proof


def thresholds(n, g, batch, w):
    """Stable weighted order statistics. All copies of the held cluster are excluded."""
    out = {}
    for b in np.unique(batch):
        for j in range(w.shape[1]):
            rest = np.flatnonzero((batch==b)&(g!=j))
            order = rest[np.argsort(-n[rest],kind="stable")]
            counts = np.cumsum(w[:,g[order]],axis=1,dtype=np.int32)
            check((counts[:,-1]>0).all(), "empty calibration")
            for t in TARGETS:
                k = counts[:,-1]*t//100
                out[b,j,t] = n[order[(counts>k[:,None]).argmax(axis=1)]]
    return out


def gates(n, v, g, batch, w, limits):
    """Rates on every paired draw plus thresholds and decisions on the original pairs."""
    rates, decisions = {}, {}
    total = w @ np.bincount(g,minlength=w.shape[1])
    for (b,j,t),cut in limits.items():
        take = (batch==b)&(g==j)
        decisions.setdefault("t"+str(t),np.empty(len(g)))[take] = cut[0]
        for name, x in (("hit",v),("fp",n)):
            key = name+str(t)
            flags = x[take][None,:]>cut[:,None]
            decisions.setdefault(key,np.empty(len(g),dtype=int))[take] = flags[0]
            if key not in rates:
                rates[key] = np.zeros(len(w))
            rates[key] += w[:,j]*flags.sum(1)
    return {k:x/total for k,x in rates.items()}, decisions


def arm_stats(rows, g, batch, cam, w, control):
    def col(k):
        return np.array([float(r[k]) for r in rows])
    n, v = col("n"), col("v")
    check(np.isfinite(n).all() and np.isfinite(v).all() and
          np.allclose(v-n,col("D"),rtol=0,atol=1e-9) and
          np.allclose((v+n)/2,col("C"),rtol=0,atol=1e-9), "margin identity")
    raw = dict(mN=n, mV=v, D=v-n, C=(v+n)/2, rank=(v>n).astype(int))
    for side, metric in (("N","fp"), ("V","hit")):
        pred = np.array([r[side+"_binary_pred"] for r in rows])
        raw["first_"+metric] = (pred=="Yes").astype(int)
        raw[side+"_correct"] = (pred==("No" if side=="N" else "Yes")).astype(int)
        raw[side+"_invalid"] = (pred=="").astype(int)
    raw["both_binary"] = raw["N_correct"]*raw["V_correct"]
    k = w.shape[1]
    # Every product has the same number of observations within every stratum.
    rates = {key:w@np.bincount(g,weights=x,minlength=k)/len(g) for key,x in raw.items()}
    for key, strata in (("within_auc",np.zeros(len(g))), ("camera_auc",cam), ("batch_within_auc",batch)):
        group = []
        for j in range(k):
            indices = [(g==j)&(strata==s) for s in np.unique(strata)]
            group.append(np.mean([auc(v[idx],n[idx]) for idx in indices]))
        rates[key] = w@group/k
    own = thresholds(n,g,batch,w)
    for policy, limits in (("batch",own),("control",control if control is not None else own)):
        scores, choices = gates(n,v,g,batch,w,limits)
        for key, arr in choices.items():
            raw[policy+"_"+key] = arr
        for key, arr in scores.items():
            check(np.isclose(arr[0],choices[key].mean()), "decision reconstruction")
            rates[policy+"_"+key] = arr
    return rates, raw, own


def intervals(stats, effects, n):
    """The model contrast uses the very same draws and excludes unscaled margins."""
    for name, terms in effects.items():
        for metric in next(iter(stats.values())):
            draws = {m:sum(f*stats[m+"."+c][metric] for c,f in terms.items()) for m in MODELS}
            if metric not in MARGINS:
                draws["ad-qwen"] = draws["ad"]-draws["qwen"]
            for model,x in draws.items():
                lo,hi = np.quantile(x[1:],[.025,.975])
                yield dict(model=model,contrast=name,metric=metric,n=n,value=x[0],lo=lo,hi=hi,draws=len(x)-1)


def transitions(raw, groups):
    """0→1 and 1→0 name literal events. For fp they mean added and removed false alarms."""
    for source, before in raw.items():
        for target, after in raw.items():
            if source==target or groups[source]!=groups[target]:
                continue
            for key, x in before.items():
                if key in MARGINS or key.startswith(("batch_t","control_t")):
                    continue
                y = after[key]
                z = np.bincount(2*x+y,minlength=4)
                yield dict(reference=source,arm=target,metric=key,n=len(x),both_zero=z[0],
                           zero_to_one=z[1],one_to_zero=z[2],both_one=z[3])


def run(study, cases, config, out):
    check(not out.exists(), "existing output")
    cases = [p.resolve(strict=True) for p in cases]
    config = config.resolve(strict=True)
    controls, effects = design(study)
    data, ids, g, batch, cam, proof = load_inputs(cases,config,controls)
    w = bootstrap(18,DRAWS,SEED)
    stats, raw, groups = {}, {}, {}
    decisions, points = [], []
    for m in MODELS:
        for base in sorted(set(controls.values())):
            limits = None
            for cell in [base]+sorted(c for c,v in controls.items() if c!=base and v==base):
                a = m+"."+cell
                groups[a] = m+"."+base
                rows = [data[a][i] for i in ids]
                stats[a], raw[a], own = arm_stats(rows,g,batch,cam,w,limits)
                if cell==base:
                    limits = own
                for j,r in enumerate(rows):
                    decisions.append(dict(arm=a,control=groups[a],pair_id=ids[j],product=r["product"],
                                          camera=cam[j],batch=batch[j],**{k:x[j] for k,x in raw[a].items()}))
                for label in ["all",*SPLITS]:
                    use = np.ones(len(g),dtype=bool) if label=="all" else batch==label
                    d = dict(arm=a,control=groups[a],batch=label,n=int(use.sum()))
                    for k,x in raw[a].items():
                        if not k.startswith(("batch_t","control_t")):
                            d[k] = x[use].mean() if k in MARGINS else int(x[use].sum())
                    points.append(d)
    cells = {c:{c:1} for c in controls}
    out.mkdir(parents=True,exist_ok=False)
    for name,table in (("main",points), ("decisions",decisions), ("flips",list(transitions(raw,groups))),
                       ("ci",list(intervals(stats,cells,len(ids)))), ("factor",list(intervals(stats,effects,len(ids))))):
        emit(out/(name+".csv"),table)
    write_json(out/"audit.json",dict(study=study,inputs=proof,arms=groups,n=len(ids),effects=effects,
        sha={p.name:digest(p) for p in out.glob("*.csv")},draws=DRAWS,seed=SEED,
        code={f:digest(Path(__file__).with_name(f)) for f in ("inc_camera_stats.py","inc_stats.py",
                                                              "inc_parent.py","config.py","runlog.py")},
        notes=["J5 signs follow contrast names. R1 is evaluated against the 00 control as natural variation.",
               "J7 letters a/b = R1, c/d = R2, b/d shift camera. Selection first, read second.",
               "Main contains means of mN/mV/D/C and counts. CI and factor use means and rates.",
               "Camera AUC compares V vs N within product and camera, ties half. Rank uses strict V>N.",
               "First hit/fp use first-token Yes. N_correct requires No, V_correct requires Yes.",
               "Two-sided percentile intervals share product draws. Only within-model margin contrasts.",
               "Each batch refits gates excluding every copy of held product. Strict score > cutoff.",
               "batch_* uses own gate. control_* uses arms[arm] gate. Primary batch_hit10, report fp too.",
               "J7 select/read/both positive means matched higher. Interaction is 00-01-10+11.",
               "J7 same-cross subtracts mean effects across different objects from same-object effects.",
               "For fp transitions 0->1 adds errors. For correctness 0->1 rescues."]))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",required=True,choices=["J5","J7"])
    parser.add_argument("--cases",required=True,type=Path,nargs="+")
    parser.add_argument("--config",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    run(**vars(parser.parse_args()))
