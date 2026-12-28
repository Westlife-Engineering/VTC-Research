"""A3c. Paired visibility calibration and strict attribute reconstruction after Global/wide training."""
import argparse
from collections import Counter
import csv
from itertools import product
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from . import alarm_decision as ad
from .control_score import digest, read, stable
from .field_order import top
from .score_io import check, FIELDS, NONE

EXP = Path(__file__).resolve().parents[1]
A3 = "specialization-20261228T054332Z-gpu41-f28e0ea2-333e-494f-84e7-db0724a213ee"
A3_SHA = "c04c08da1b2e1c80a66c37ace7ce932e7cad1e1d2c9d5e13ee0e6cf3fe2bd1b5"
PLANS = {"dev":"ae3fc6e167f49cf8d936c97f073835dd03164afb2939edb59a56ec9b695f72b2",
         "cal":"6ff0fd70d53d2091baefe6aeff1e20898994d92d8fd62caf3622c384cce4a5a1"}
BUDGETS = (16,64)
TRAIN = ("global","wide")
GRID = {f"ag3_{m}{t}_{k}":(m,t,k) for m,t,k in product(TRAIN,BUDGETS,BUDGETS)}
SEED, DRAWS = 20261228, 2000
ORDERS = ("mean","original","reverse")
SUBSETS = ("visible","normal","invisible")


def plans(root):
    src = root/"scores"/A3/"summary.json"
    check(digest(src) == A3_SHA, "A3 parent")
    parent = read(src)
    training = {(r["train"],r["t"]):r for r in parent["training"] if r["train"] in TRAIN}
    jobs = {}
    for kind, sha in PLANS.items():
        path = EXP/"configs"/f"ag3-{kind}.json"
        check(digest(path) == sha, "changed plan")
        plan = read(path)
        panels = ad.CAL if kind == "cal" else ad.DEV
        fields = FIELDS[:1] if kind == "cal" else FIELDS[:3]
        for j in plan["jobs"]:
            c = dict(plan["common"], **j)
            adapter = c["adapter"]
            m,t,k = GRID[adapter]
            train = training[m,t]
            label = f"AG3-{kind}-{adapter}"
            check(c["label"] == label and c["routes"] == ["wide"] and c["arch"] == "m512"
                  and c["k"] == k and c["micro_eval"] == 1 and set(c["panels"]) == panels
                  and c["fields"] == list(fields) and c["parents"] == [train["run"]]
                  and Path(c["init"]) == root/"runs"/train["run"]/"step-00384.pt"
                  and label not in jobs, "unexpected AG3 config")
            jobs[label] = c, train
    check(len(jobs) == 16, "incomplete grid")
    return jobs


def collect(root, dirs):
    pending, locks, cards = plans(root), {}, {}
    for d in dirs:
        check(d.resolve() == root/"runs"/d.name, "Run outside root")
        path = EXP/"results"/"runs"/(d.name+".json")
        card = read(path)
        label = card["label"]
        check(label in pending and card["run_id"] == d.name and card["status"] == "passed"
              and card["action"] == "eval", "unregistered or repeated AG3 evaluation")
        expected, tr = pending.pop(label)
        c = read(d/"config.json")
        check(all(c[key] == v for key,v in expected.items()) and c["init_sha256"] == tr["hashes"]["step-00384.pt"]
              and card["acceptance"]["weights"] == tr["weights"] and c["seed"] == 42
              and not any(c.get(key) for key in ("feature","control","key_access","w2","mass_base","action_sha256")),
              "training identity or protocol drift")
        snapshot = Path(c["source_dir"])
        hashes = read(snapshot/"sha256.json")
        for module in ("host","routes","routes_map","worker","learn"):
            file = f"lt/{module}.py"
            check(digest(snapshot/file) == hashes[file], "changed implementation")
            stable(locks,module,hashes[file],"deployment implementation")
        cards[label] = dict(run=d.name,sha256=digest(path),train=tr["run"])
    check(not pending, "incomplete evaluation")
    panels, vis, preds, meta = ad.collect(root, dirs)
    check(set(preds) == set(vis) == {name+"/wide" for name in GRID}, "incomplete arms")
    for name in ad.DEVS:
        check(Counter(r["visibility"] for r in panels[name]) == dict(visible=96,normal=48,invisible=48),
              "development counts")
    meta.update(cards=cards,plans=PLANS,parent=A3,parent_sha256=A3_SHA,operators_verified=locks)
    return panels, vis, preds, meta


def answers(row, other, records, mode):
    """Average semantic scores, not letters. Single-order raw answers remain literal."""
    check(mode in ORDERS, "order")
    out = {}
    for f in FIELDS[:3]:
        a,b = row["questions"][f], other["questions"][f]
        pa,pb = records[a["question_id"]],records[b["question_id"]]
        x,y = [dict(zip(p["option_order"],p["logits"],strict=True)) for p in (pa,pb)]
        truth = a["semantic_answer"]
        check(truth == b["semantic_answer"] and x.keys() == y.keys(), "different semantic menus")
        if mode == "mean":
            scores = {n:(x[n]+y[n])/2 for n in x}
            raw = top(scores)
        else:
            q,p,scores = (a,pa,x) if mode == "original" else (b,pb,y)
            raw = q["option_ids"].get(p["pred"])
        null = "No" if f == "vis" else NONE
        out[f+"_alarm"] = raw not in (None,null)
        out[f+"_hit"] = raw == truth
        out[f+"_invalid"] = raw is None
        no = scores.pop(null)
        out[f+"_margin"] = max(scores.values()) - no
        if f != "vis":
            out[f+"_strict"] = truth in scores and scores[truth] > max(v for n,v in scores.items() if n != truth)
    out["attrs"] = out["type_hit"] and out["loc_hit"]
    out["strict"] = out["type_strict"] and out["loc_strict"]
    out["native"] = out["vis_hit"] and out["attrs"]
    return out


def inputs(panels, vis, pred):
    dev, cal, ref = ad.align(panels, vis, pred)
    pairs = []
    for panel in ad.DEVS:
        rev = {r["view_id"]:r for r in panels[panel+"_rev"]}
        pairs.extend((r,rev[r["view_id"]]) for r in panels[panel])
    for mode in ORDERS:
        obs = [answers(a,b,pred,mode) for a,b in pairs]
        x = {key:np.array([r[key] for r in obs]) for key in obs[0]}
        for i, ((a,_),d) in enumerate(zip(pairs,dev,strict=True)):
            check(a["view_id"] == d["view_id"] and x["vis_margin"][i] == d[mode+"_margin"], "alignment")
            if mode != "mean" and d["visibility"] == "visible":
                item = d[mode+"_items"]
                check(x["native"][i] == item["three"] and x["strict"][i] == item["unique_attrs"],
                      "literal or unique mismatch")
        yield mode, x, np.array([r[mode+"_margin"] for r in cal]), ref


def sample_weights(rows, cal, draws):
    cats = sorted({r["category"] for r in rows})
    idx = {c:i for i,c in enumerate(cats)}
    check(len(cats) == 24 and Counter(r["category"] for r in cal) == {c:20 for c in cats},
          "calibration product coverage")
    samples = np.random.default_rng(SEED).multinomial(len(cats),np.full(len(cats),1/len(cats)),draws)
    weights = np.vstack([np.ones(len(cats),int),samples])
    return [weights[:,[idx[r["category"]] for r in panel]] for panel in (rows,cal)]


def gate(values, fit, weights, pct, info, thresholds, reference=None):
    cut,_ = ad.cuts(fit,weights,pct)
    size = len(fit)
    n = int(sum(fit > cut[0]))
    check(cut[0] == sorted(fit,reverse=True)[size*pct//100] and n*100 <= size*pct, "quantile")
    if reference is not None:
        check(size == 480 and cut[0] == reference["threshold"] and n == reference["cal_alarms"],
              "visibility threshold disagreement")
    thresholds.append(dict(**info,pct=pct,threshold=cut[0],fit_n=size,fit_alarms=n,ties=int(sum(fit == cut[0]))))
    return values > cut[:,None]


def dev_gates(x, member, normal, dw, pct, info, thresholds):
    """Every item uses only the other development panel's normal images for its three cuts."""
    by_field = {}
    for field in FIELDS[:3]:
        z = x[field+"_margin"]
        gates = np.zeros_like(dw,dtype=bool)
        for panel in ad.DEVS:
            test = member == panel
            fit = normal & ~test
            check(sum(fit) == 48 and sum(test) == 192, "two-fold calibration")
            gates[:,test] = gate(z[test],z[fit],dw[:,fit],pct,
                                 dict(**info,fit="dev_other",test=panel,field=field),thresholds)
        by_field[field] = gates
    return by_field


def decisions(x, cal, ref, member, normal, dw, cw, info, thresholds):
    """Independent visibility and exploratory three-cut reconstruction are separate protocols."""
    def raw(names):
        return {n:x[n][None,:] for n in names}
    yield "base", 0, raw(("native","attrs","strict","loc_strict","type_strict","vis_alarm",
                          "loc_alarm","type_alarm","type_invalid","loc_invalid","vis_invalid")) | {
                              "three":x["native"][None,:],
                              "forced":(x["strict"] & x["vis_alarm"])[None,:]}
    for pct in (5,10):
        alarm = gate(x["vis_margin"],cal,cw,pct,dict(**info,fit="cal",test="both",field="vis"),thresholds,
                     ref[info["mode"],str(pct)+"%"])
        yield "cal", pct, dict(vis_alarm=alarm,three=alarm & x["strict"],
                               keep_attrs=alarm & x["attrs"],location=alarm & x["loc_strict"],
                               defect_type=alarm & x["type_strict"])
        gates = dev_gates(x,member,normal,dw,pct,info,thresholds)
        all_three = gates["vis"] & gates["type"] & gates["loc"]
        yield "dev_other", pct, dict(vis_alarm=gates["vis"],type_alarm=gates["type"],loc_alarm=gates["loc"],
                                     all_alarm=all_three,three=all_three & x["strict"])


def summarize(rows, member, dw, protocols):
    visible = np.array([r["visibility"] for r in rows])
    masks = {}
    for panel,subset in product((*ad.DEVS,"pooled"),SUBSETS):
        mask = ((member == panel) | (panel == "pooled")) & (visible == subset)
        weights = dw[:,mask]
        masks[panel,subset] = mask, weights, weights.sum(1)
    out = {}
    for method,pct,metrics in protocols:
        for (panel,subset),(mask,weights,denom) in masks.items():
            for metric,values in metrics.items():
                if subset != "visible" and not metric.endswith(("_alarm","_invalid")):
                    continue
                chosen = values[:,mask]
                with np.errstate(invalid="ignore"):
                    mean = (chosen*weights).sum(1) / denom
                point = chosen[0].astype(int)
                check(abs(point.mean() - mean[0]) < 1e-12, "bootstrap point mismatch")
                out[panel,subset,method,pct,metric] = point,mean
    return out


def compare(tables, data, info):
    g, w = data["global"], data["wide"]
    check(g.keys() == w.keys(), "different metrics")
    for key, (a,u) in g.items():
        panel,subset,method,pct,metric = key
        b,v = w[key]
        head = dict(**info,panel=panel,subset=subset,method=method,pct=pct,metric=metric,n=len(a))
        delta = u-v
        tables["effects"].append(dict(**head,global_count=int(a.sum()),wide_count=int(b.sum()),
                                      gain=int(sum(a>b)),loss=int(sum(a<b)),diff=delta[0],**ad.interval(delta)))
        if method != "base" and metric in ("three","keep_attrs","vis_alarm","type_alarm","loc_alarm"):
            baselines = ["three","forced"] if metric in ("three","keep_attrs") else [metric]
            for baseline in baselines:
                ref = (panel,subset,"base",0,baseline)
                aa,uu = g[ref]
                bb,vv = w[ref]
                shift = delta - (uu-vv)
                tables["change"].append(dict(**head,baseline=baseline,global_up=int(sum(a>aa)),
                                             global_down=int(sum(a<aa)),wide_up=int(sum(b>bb)),
                                             wide_down=int(sum(b<bb)),shift=shift[0],**ad.interval(shift)))
        if subset == "visible" and metric == "three":
            p = g[panel,subset,method,pct,"vis_alarm"][0]
            q = w[panel,subset,method,pct,"vis_alarm"][0]
            strict_g = g[panel,subset,"base",0,"strict"][0]
            strict_w = w[panel,subset,"base",0,"strict"][0]
            common = (strict_g == 1) & (strict_w == 1)
            tables["transitions"].append(dict(**head,gain=int(sum(a>b)),loss=int(sum(a<b)),
                gain_alarm=int(sum((a>b)&(p>q))),loss_alarm=int(sum((b>a)&(q>p))),
                gain_both_strict=int(sum((a>b)&common)),loss_both_strict=int(sum((b>a)&common))))
    return {key:u-w[key][1] for key,(_,u) in g.items()}


def analyze(panels, vis, preds, draws):
    rows = [r for panel in ad.DEVS for r in panels[panel]]
    member = np.array([name for name in ad.DEVS for _ in panels[name]])
    normal = np.array([r["visibility"] == "normal" for r in rows])
    dw,cw = sample_weights(rows,panels["cal"],draws)
    tables = dict(thresholds=[],effects=[],change=[],transitions=[],budget=[])
    differences = {}
    for t,k in product(BUDGETS,BUDGETS):
        data = {mode:{} for mode in ORDERS}
        for m in TRAIN:
            arm = f"ag3_{m}{t}_{k}/wide"
            for mode,x,cal,ref in inputs(panels,vis[arm],preds[arm]):
                info = dict(t=t,k=k,mode=mode,train=m)
                policies = decisions(x,cal,ref,member,normal,dw,cw,info,tables["thresholds"])
                data[mode][m] = summarize(rows,member,dw,policies)
        for mode in ORDERS:
            differences[t,k,mode] = compare(tables,data[mode],dict(t=t,k=k,mode=mode))
    # At fixed deployment budget, compare the G-W difference for matched vs exchanged training budgets.
    for k,mode in product(BUDGETS,ORDERS):
        for key,matched in differences[k,k,mode].items():
            panel,subset,method,pct,metric = key
            effect = matched - differences[80-k,k,mode][key]
            tables["budget"].append(dict(k=k,mode=mode,panel=panel,subset=subset,method=method,pct=pct,
                                         metric=metric,matched_minus_cross=effect[0],**ad.interval(effect)))
    return tables


def main():
    started = time.monotonic()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", nargs=16, type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    root = Path(os.environ["LT_ROOT"])
    check(os.environ["CUDA_VISIBLE_DEVICES"] == "" and os.sched_getaffinity(0) <= set(range(24,28)),
          "CPU only")
    check(args.out.resolve().parent == root/"scores" and args.out.name.startswith("global-calibration-")
          and not args.out.exists(), "new output directory")
    panels,vis,preds,meta = collect(root,args.runs)
    tables = analyze(panels,vis,preds,DRAWS)
    sources = ("global_calibration","alarm_decision","control_score","field_order","score_io","score","score_compare")
    meta.update(bootstrap=DRAWS,seed=SEED,cluster="category",command=[sys.executable,"-m","lt.global_calibration",
                *sys.argv[1:]],python=sys.version,numpy=np.__version__,cpu=sorted(os.sched_getaffinity(0)),
                source={n:digest(EXP/"lt"/(n+".py")) for n in sources},wall_to_save_s=time.monotonic()-started)
    args.out.mkdir()
    meta["outputs"] = {}
    for name,records in tables.items():
        path = args.out/(name+".csv")
        with path.open("x",newline="",encoding="utf-8") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        meta["outputs"][path.name] = digest(path)
    with (args.out/"summary.json").open("x") as stream:
        json.dump(meta,stream,indent=2,allow_nan=False)
    print(args.out,digest(args.out/"summary.json"),{name:len(x) for name,x in tables.items()})


if __name__ == "__main__":
    main()
