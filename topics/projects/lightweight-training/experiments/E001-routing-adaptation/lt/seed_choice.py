"""A9. Isolate four-point selection from recheck and pair products across initializations."""
import argparse
import ast
import csv
import gzip
import json
import math
import os
from pathlib import Path
import re
import sys

import numpy as np

from . import fit_choice as fc, fit_probe as fp, fit_read as fr, rate_grid as rg, rate_probe as rp
from . import seed_probe as sp, seed_training as st
from .locks import ROOT, digest
from .records import RUNS, labels, new
from .score_io import check, unique_keys
from .seed_training import MODES, NETS, SEEDS, STEPS, read

RECEIPT = "seed_choices.json"
A6_SHA = "d9078d76ec29dda9942f709f335300b21177c5c247fe5e42427e2f6a4e7649be"
POLICIES = ("96","384","old","chosen")
OLD = {"m512":288, "m1536":192, "t320":192}


def resolve(a,m,t,s):
    check(a in NETS and m in MODES and type(t) is type(s) is int and t in STEPS and s in SEEDS,
          "seed endpoint")
    return a, "original" if t == 96 else m, t, s


def candidates():
    return list(dict.fromkeys(resolve(a,m,t,s) for s in SEEDS for a in NETS for m in MODES for t in STEPS))


def choose(data, fixed, weights):
    check(set(data) == set(fixed) == set(candidates()), "incomplete grid")
    grid, decisions = [], []
    for s in SEEDS:
        for a in NETS:
            for m in MODES:
                keys = [resolve(a,m,t,s) for t in STEPS]
                losses = np.stack([data[k]["ce"] for k in keys])
                train = [float(fixed[k]["ce"].mean()) for k in keys]
                best,_,freq,_,gap = fc.select(losses,weights)
                for j,t in enumerate(STEPS):
                    lo,hi = fc.ci(gap[:,j])
                    row = dict(arch=a,mode=m,seed=s,step=t,selected=int(j==best),ce=float(losses[j].mean()),
                               first192_ce=train[j],frequency=float(freq[j]),
                               gap=float((losses[j]-losses[best]).mean()),lo=lo,hi=hi)
                    grid.append(row)
                    if j == best:
                        decisions.append(row)
    return grid, decisions


def endpoints(decisions):
    winners = {(r["arch"],r["mode"],r["seed"]):r["step"] for r in decisions}
    check(len(winners) == len(decisions) and all(r["selected"] == 1 for r in decisions)
          and set(winners) == {(a,m,s) for a in NETS for m in MODES for s in SEEDS}, "selection coverage")
    cells = {}
    for (a,m,s),step in winners.items():
        old = winners[a,m,42]
        check(old == (384 if m == "original" else OLD[a]), "A6 winner changed")
        for z,t in zip(POLICIES,(96,384,old,step),strict=True):
            cells[a,m,z,s] = resolve(a,m,t,s)
    return cells


def release(decisions, refs, a6):
    check(set(refs) == set(candidates()) and all(re.fullmatch("[0-9a-f]{64}",h) for h in refs.values()),
          "candidate weights")
    required = sorted(set(endpoints(decisions).values()))
    todo = {}
    for k in required:
        a,m,t,s = k
        if s == 42:
            name = fp.plan("recheck",*fc.key(a,m,t))["label"]
            check(a6["evaluations"].get(name) == refs[k], "A6 recheck coverage")
        else:
            todo[sp.plan("recheck",*k)["label"]] = refs[k]
    return dict(required=[list(k) for k in required], evaluations=todo,
                selected_weights=[[*k,refs[k]] for k in required])


def modules():
    return dict(st.modules(), **{k:digest(Path(__file__).with_name(k+".py")) for k in
                ("seed_probe","seed_choice","rate_grid","rate_probe","fit_choice","fit_probe",
                 "fit_read","score_io","routes")})


def directory(path):
    check(path.resolve() == path and path.parent == ROOT/"scores", "scores location")
    return path


def training(path):
    parents, jobs = st.roster()
    r = read(directory(path)/"summary.json")
    reports = r["runs"]
    check(r["preflight"] is False and r["preregistration"] == st.PLAN and r["configs"] == st.CONFIGS
          and r["modules"] == st.modules() and r["env"] == st.ft.ENV and r["model"] == st.ft.HOST
          and set(r["outputs"]) == {"costs.csv","steps.csv","segments.csv"}
          and all(digest(path/k) == h for k,h in r["outputs"].items())
          and set(reports) == parents.keys() | jobs.keys() | {"A1-"+a for a in NETS}, "training audit")
    for name,report in reports.items():
        report["saved"] = {int(k):v for k,v in report["saved"].items()}
        for run in report["runs"]:
            d = RUNS/run["run"]
            check(d.parent == RUNS and d.resolve() == d and digest(d/"evidence.json") == run["evidence"]
                  and digest(st.ft.REGISTER/(d.name+".json")) == run["register"], "training evidence")
        if name in parents:
            check(report["runs"][-1]["run"] == parents[name], "A6 parent")
    st.compare(reports)
    points = {}
    for k in candidates():
        a,m,t,s = k
        owner = "A1-"+a if s == 42 and t == 96 else st.owner(a,m,s)
        points[k] = reports[owner]["saved"][t]
    return points


def locked_a6(path):
    check(digest(directory(path)/"summary.json") == A6_SHA, "wrong A6 selection")
    return rg.load_a6(path)


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def verify_grid(grid, decisions, a6path, a6):
    check([(r["arch"],r["mode"],r["step"],r["seed"]) for r in grid] ==
          [(a,m,t,s) for s in SEEDS for a in NETS for m in MODES for t in STEPS]
          and all(math.isfinite(r["ce"]) and r["ce"] >= 0 for r in grid), "selection grid")
    winners = [min(grid[i:i+4],key=lambda r:r["ce"]) for i in range(0,len(grid),4)]
    check(winners == decisions == [r for r in grid if r["selected"]], "selection tie order")
    old = {(r["arch"],r["phase"],int(r["step"])):r for r in table(a6path/"selection.csv")}
    choices = {(r["arch"],r["phase"]):r["minimum"] for r in a6["decisions"]}
    for r in grid:
        if r["seed"] == 42:
            k = r["arch"],r["mode"],r["step"]
            row = old[k]
            check(float(row["select_ce"]) == r["ce"] and float(row["first192_ce"]) == r["first192_ce"]
                  and bool(r["selected"]) == (choices[k[:2]] == k[2]), "A6 replay")


def audit_receipt(path):
    d = directory(path.parent)
    check(path.resolve() == path and path.name == RECEIPT, "receipt location")
    report,c = read(d/"summary.json"),read(path)
    outputs = report["outputs"]
    check(report["stage"] == "select" and report["choice"] is None and report["modules"] == modules()
          and report["version"] == c["version"] == sp.VERSION and report["seed"] == fc.SEED
          and report["draws"] == fc.DRAWS and set(outputs) == {RECEIPT,"sources.csv","metrics.csv",
              "training.csv","grid.csv","decisions.csv","comparisons.csv","endpoints.csv","strata.csv"}
          and all((d/f).resolve() == d/f and digest(d/f) == h for f,h in outputs.items()),
          "selection evidence")
    a6path, audit = Path(c["a6"]),Path(c["training"])
    a6 = locked_a6(a6path)
    check(c["preregistration"] == st.PLAN and c["panels"] == fp.LOCK and c["anchor"] == rp.ANCHOR_SHA
          and digest(a6path/"choices.json") == c["a6_choices"] == report["a6"]
          and digest(audit/"summary.json") == c["training_hash"] == report["training"], "study locks")
    verify_grid(c["grid"],c["decisions"],a6path,a6)
    refs = {k:v["file"] for k,v in training(audit).items()}
    check(c["candidate_weights"] == [[*k,refs[k]] for k in candidates()]
          and all(c[k] == v for k,v in release(c["decisions"],refs,a6).items()), "unapproved recheck")
    return c


def source(c, locks):
    src = Path(c["source_dir"])
    index = read(src/"sha256.json")
    for field in ("env_hash","dataset_revision","model_revision","precision","attention"):
        fr.stable(locks,field,c[field])
    for name in ("fit_probe","learn","host","routes","seed_probe","seed_training","worker"):
        f = f"lt/{name}.py"
        h = digest(src/f)
        check(h == index[f], "snapshot "+f)
        if name != "worker":
            fr.stable(locks,f,h)
        if name in ("seed_probe","seed_training"):
            check(h == digest(Path(__file__).with_name(name+".py")), "A9 worker changed")
        if name in ("fit_probe","seed_probe","worker"):
            symbol = "task_ce" if name == "worker" else "evaluate"
            node, = (n for n in ast.parse((src/f).read_bytes()).body if getattr(n,"name",None) == symbol)
            fr.stable(locks,symbol,ast.dump(node))


def new_run(d, stage, key, locks, choice, point):
    c,_ = fr.receipt(d,"eval")
    check(all(c[k] == v for k,v in sp.plan(stage,*key).items())
          and c.get("fit_choice") == (str(choice) if choice else None), "job or choice")
    source(c,locks)
    a,m,t,_ = key
    init = Path(c["init"])
    result = read(d/"result.json")
    check(init.parent.name == point["run"] and c["init_sha256"] == point["file"]
          and result["weights"] == point["weights"] and result["checkpoint"] == t
          and result["fit_probe"] == sp.VERSION, "checkpoint provenance")
    rows = []
    for file,h in c["manifests"].items():
        group,actual = fr.manifest(Path(file).stem)
        check(actual == h, "manifest digest")
        rows.extend(group)
    tags = sp.check_lock(c,rows)
    n = len(rows)
    check(result["items"] == result["processed"] == n and result["cache_hits"] == 2*n
          and result["predictions"] == 3*n and not result["cache_writes"]
          and set(result["counts"]) == set(result["panel_ce"]) == set(c["panels"]), "coverage")
    obs = {p:[] for p in c["panels"]}
    with gzip.open(d/"layouts.jsonl.gz","rt") as layouts, (d/"pred.jsonl").open() as answers:
        for j,(row,(panel,i)) in enumerate(zip(rows,tags,strict=True)):
            layout = json.loads(next(layouts), object_pairs_hook=unique_keys)
            triple = [json.loads(next(answers), object_pairs_hook=unique_keys) for _ in range(3)]
            obs[panel].append(fr.triplet(d,c,row,panel,i,j,layout,triple))
            trace = fr.sha([row["view_id"],layout["route"],row["support_view_ids"][:1],
                            [p["question_id"] for p in triple],[p["length"] for p in triple],layout["slots"]])
            check(row["view_id"] in locks, "missing A6 layout")
            fr.stable(locks,row["view_id"],(trace,tuple(layout["positions"])))
        check(not answers.readline() and not layouts.readline(), "trailing predictions")
    arrays = {}
    for panel,items in obs.items():
        data = {k:np.array([v[k] for v in items],float) for k in items[0]}
        check(len(items) == result["counts"][panel] == len(fr.manifest(panel)[0])
              and math.isclose(float(data["ce"].mean()),result["panel_ce"][panel],abs_tol=2e-6),
              "panel CE or size")
        arrays[panel] = data
    return arrays,dict(label=c["label"],run=d.name,parent=init.parent.name,checkpoint_sha256=point["file"],
                       weights=point["weights"],config=digest(d/"config.json"),evidence=digest(d/"evidence.json"),
                       source_hash=c["source_hash"],stage=stage,arch=a,phase=m,step=t)


def collect(a6path, points, locks, receipt=None, choice=None, recheck=None):
    stage = "recheck" if receipt else "select"
    check((receipt is None) == (choice is None) == (recheck is None), "selection boundary")
    keys = [tuple(k) for k in receipt["required"]] if receipt else candidates()
    keys.sort(key=lambda k:k[3] != 42)
    if receipt:
        frozen = rg.frozen(directory(recheck),stage)
        check(frozen["choice"] == receipt["a6_choices"], "A6 recheck receipt")
    old = table((recheck or a6path)/"sources.csv")
    by_label = {v["label"]:v for v in old}
    check(len(by_label) == len(old), "duplicate A6 source")
    names = [sp.plan(stage,*k)["label"] for k in keys if k[3] != 42]
    dirs = dict(zip(names,labels(*names),strict=True))
    data, fixed, sources = {}, {}, []
    for k in keys:
        a,m,t,s = k
        if s == 42:
            old_key = fc.key(a,m,t)
            name = fp.plan(stage,*old_key)["label"]
            rec = by_label[name]
            d = RUNS/rec["run"]
            arrays,meta = fr.parse(d,stage,*old_key,locks,a6path/"choices.json" if receipt else None)
            check({key:str(v) for key,v in meta.items()} == rec, "A6 source evidence")
        else:
            d = dirs[sp.plan(stage,*k)["label"]]
            arrays,meta = new_run(d,stage,k,locks,choice,points[k])
        check((meta["parent"],meta["weights"],meta["checkpoint_sha256"]) ==
              tuple(points[k][f] for f in ("run","weights","file")), "training and eval mismatch")
        if not receipt:
            tag, = set(arrays)-set(fp.HOLD.values())
            rows,h = fr.manifest(rp.ANCHOR)
            check(h == rp.ANCHOR_SHA and rows == fr.manifest(tag)[0][:192], "anchor identity")
            fixed[k] = {f:v[:192] for f,v in arrays[tag].items()}
        data[k] = arrays[fp.HOLD[stage]]
        result = read(d/"exit.json")
        sources.append(dict(meta,seed=s,mode=m,reused=int(s==42),gpu_hours=result["gpu_hours"]))
        print(meta["label"], d.name, "verified", flush=True)
    return data, fixed, sources


def contrasts(v):
    """All subtractions are right minus left, retaining the same seeds and items."""
    for z in POLICIES:
        gaps = {}
        for a in NETS:
            left,right = v[a,"repeat",z],v[a,"original",z]
            yield a,"original_minus_repeat",z,left,right
            gaps[a] = right-left
        for m in MODES:
            yield "t320-m512",m,z,v["m512",m,z],v["t320",m,z]
        yield "interaction","original_minus_repeat",z,gaps["m512"],gaps["t320"]
    for a in NETS:
        for m in MODES:
            for z in ("old","chosen","96"):
                yield a,"384_minus_"+z,m,v[a,m,z],v[a,m,"384"]


def auc_draws(scores,visible,products,w):
    """Aggregate positive/negative wins by product pair. Draw both margins jointly."""
    names,idx,inv = np.unique(products,return_index=True,return_inverse=True)
    pos,neg = scores[visible],scores[~visible]
    pairs = (pos[:,None]>neg) + .5*(pos[:,None]==neg)
    ids = np.eye(len(names))[inv]
    p,n = ids[visible],ids[~visible]
    hits = p.T@pairs@n
    reps = w[:,idx]
    denom = (reps@p.sum(0))*(reps@n.sum(0))
    check((denom>0).all(), "empty AUROC class")
    return np.sum((reps@hits)*reps,axis=1)/denom


METRICS = [(k,"all") for k in ("ce","vis_ce","type_ce","loc_ce","hit","vis_hit","type_hit","loc_hit",
                              "invalid","brier","auroc")] + [
    ("singles","visible"),("joint_strict","visible"),("type_hit","visible"),("loc_hit","visible"),
    ("vis_alarm","visible"),("vis_alarm","normal"),("vis_alarm","invisible")]


def paired(data,rows,decisions,weights,metrics=METRICS):
    cells = endpoints(decisions)
    check(set(cells.values()) <= set(data), "missing endpoint")
    state = np.array([r["visibility"] for r in rows])
    products = np.array([r["category"] for r in rows])
    result, pairs = [], []
    keys = list(dict.fromkeys(k[:3] for k in cells))
    for field,subset in metrics:
        keep = (state == subset) if subset != "all" else np.ones(len(rows),bool)
        w = weights[:,keep]
        check(keep.any() and (w.sum(axis=1)>0).all(), "empty product draw")
        w = w/w.sum(axis=1,keepdims=True)
        metric = dict(metric=field,subset=subset,n=int(keep.sum()),draws=len(w))
        if field == "auroc":
            visible = state == "visible"
            raw = {k:np.r_[fc.auroc(visible,data[k]["vis_score"]),
                     auc_draws(data[k]["vis_score"],visible,products,w)] for k in set(cells.values())}
        else:
            raw = {k:data[k][field][keep] for k in set(cells.values())}
        v = {key:np.stack([raw[cells[(*key,s)]] for s in SEEDS]) for key in keys}

        def estimate(values):
            if field == "auroc":
                return values[...,0], values[...,1:]
            return values.mean(axis=-1), values@w.T

        def summary(values):
            # Average each matched item's seed differences before resampling. For
            # AUROC average paired U statistics within each common product draw.
            means,boots = estimate(values)
            mean,boot = estimate(values.mean(axis=0))
            for i,s in enumerate((*SEEDS,"mean")):
                lo,hi = fc.ci(boots[i] if s != "mean" else boot)
                yield s,dict(metric,seed=s,value=float(means[i] if s != "mean" else mean),lo=lo,hi=hi,
                             seed_min=float(means.min()),seed_max=float(means.max()))

        for key,values in v.items():
            a,m,z = key
            for s,stats in summary(values):
                result.append(dict(arch=a,mode=m,policy=z,step=cells[a,m,z,s][2] if s!="mean" else None,
                                   **stats))
        for a,name,z,before,after in contrasts(v):
            delta = after-before
            left,right = (x[:,0] if field == "auroc" else x.mean(axis=1) for x in (before,after))
            for i,(s,stats) in enumerate(summary(delta)):
                binary = s!="mean" and a!="interaction" and field in (
                    "vis_hit","type_hit","loc_hit","singles","joint_strict","vis_alarm")
                pairs.append(dict(arch=a,contrast=name,policy=z,
                    before=float(left[i] if s!="mean" else left.mean()),
                    after=float(right[i] if s!="mean" else right.mean()),delta=stats.pop("value"),
                    up=int((delta[i]>0).sum()) if binary else None,
                    down=int((delta[i]<0).sum()) if binary else None,**stats))
    return result,pairs


def strata(data,rows,decisions):
    cells = endpoints(decisions)
    values = {k[:3]:np.stack([data[cells[(*k[:3],s)]]["ce"] for s in SEEDS])
              for k in cells if k[3] == 42}
    subsets = dict(product=[r["category"] for r in rows],visibility=[r["visibility"] for r in rows],
                   visible_type=[r["questions"]["type"]["semantic_answer"]
                                 if r["visibility"]=="visible" else "" for r in rows])
    out = []
    for a,name,z,left,right in contrasts(values):
        if z not in ("384","chosen") and name != "384_minus_old":
            continue
        for kind,group in subsets.items():
            for value in sorted(set(group)-{""}):
                mask = np.asarray(group)==value
                diff = (right-left)[:,mask].mean(axis=1)
                for s,d in zip((*SEEDS,"mean"),[*diff,diff.mean()],strict=True):
                    out.append(dict(arch=a,contrast=name,policy=z,seed=s,kind=kind,group=value,
                                    n=int(mask.sum()),ce_delta=float(d)))
    return out


def selection(args,a6,data,fixed,sources,w):
    grid,decisions = choose(data,fixed,w)
    verify_grid(grid,decisions,args.a6,a6)
    refs = {(r["arch"],r["mode"],r["step"],r["seed"]):r["checkpoint_sha256"] for r in sources}
    return dict(version=sp.VERSION,panels=fp.LOCK,anchor=rp.ANCHOR_SHA,preregistration=st.PLAN,
                a6=str(args.a6),a6_choices=digest(args.a6/"choices.json"),training=str(args.training),
                training_hash=digest(args.training/"summary.json"),provenance=fr.sha(sources),
                grid=grid,decisions=decisions,candidate_weights=[[*k,refs[k]] for k in candidates()],
                **release(decisions,refs,a6))


def cohort(stage):
    panel = fp.HOLD[stage]
    rows,h = fr.manifest(panel)
    products = [r["category"] for r in rows]
    check(h == fp.LOCK[panel] and len(rows) == 576 and len(set(products)) == 24, "holdout")
    train = fr.manifest("a2_original_3072")[0]
    exclude = train + (fr.manifest(fp.HOLD["select"])[0] if stage == "recheck" else [])
    check(not {r["group_id"] for r in rows}.intersection(r["group_id"] for r in exclude),
          "query leakage")
    return rows,fc.product_matrix(products)


def metrics(rows,data,panel):
    return [dict(arch=a,mode=m,step=t,seed=s,**fc.line(rows,d,panel,"all")) for (a,m,t,s),d in data.items()]


def transfer(grid, recheck):
    """Transfer the fixed seed-42 repeat choice, independently of each seed's own minimum."""
    by_key = {(r["arch"],r["step"],r["seed"]):r for r in grid if r["mode"]=="repeat"}
    result = []
    for a in NETS:
        old = OLD[a]
        for s in SEEDS:
            tail = [by_key[a,t,s] for t in STEPS if t >= old]
            train = [r["first192_ce"] for r in tail]
            select = [r["ce"] for r in tail]
            delta = (recheck[a,"repeat",384,s]["ce"]-recheck[a,"repeat",old,s]["ce"]).mean()
            result.append(dict(arch=a,seed=s,old_step=old,train_delta=train[-1]-train[0],
                               select_delta=select[-1]-select[0],recheck_delta=float(delta),
                               train_falling=int(all(x>y for x,y in zip(train,train[1:]))),
                               select_worse=int(select[-1]>select[0]),recheck_worse=int(delta>0)))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training",type=Path,required=True)
    p.add_argument("--a6",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--recheck",type=Path)
    p.add_argument("--a6-recheck",type=Path)
    args = p.parse_args()
    d = directory(args.out)
    check(os.getenv("CUDA_VISIBLE_DEVICES") == "" and __debug__ and not d.exists(), "fresh CPU output")
    check(bool(args.recheck) == bool(args.a6_recheck), "need both recheck inputs")
    stage = "recheck" if args.recheck else "select"
    receipt = audit_receipt(args.recheck) if args.recheck else None
    points = training(args.training)
    a6 = locked_a6(args.a6)
    locks = {}
    rows,w = cohort("select")
    data,fixed,sources = collect(args.a6,points,locks)
    chosen = selection(args,a6,data,fixed,sources,w)
    if receipt:
        check(chosen == receipt, "selection replay mismatch")
        # This is the first use of either set of recheck predictions.
        rows,w = cohort(stage)
        data,_,sources = collect(args.a6,points,locks,receipt,args.recheck,args.a6_recheck)
        check(set(data) == {tuple(k) for k in chosen["required"]}, "recheck coverage")
    endpoints_table,comparisons = paired(data,rows,chosen["decisions"],w)
    d.mkdir()
    if not receipt:
        new(d/RECEIPT,chosen)
        for key in ("decisions","grid"):
            fc.save(d,key,chosen[key])
        fc.save(d,"training",metrics(fr.manifest(rp.ANCHOR)[0],fixed,"fixed192"))
    else:
        fc.save(d,"transfer",transfer(chosen["grid"],data))
    fc.save(d,"metrics",metrics(rows,data,fp.HOLD[stage]))
    fc.save(d,"sources",sources)
    fc.save(d,"comparisons",comparisons)
    fc.save(d,"endpoints",endpoints_table)
    fc.save(d,"strata",strata(data,rows,chosen["decisions"]))
    new(d/"summary.json",dict(outputs={f.name:digest(f) for f in d.iterdir()},stage=stage,
        version=sp.VERSION,command=sys.argv,training=chosen["training_hash"],a6=chosen["a6_choices"],
        a6_recheck=digest(args.a6_recheck/"summary.json") if receipt else None,seed=fc.SEED,draws=fc.DRAWS,
        choice=digest(args.recheck) if receipt else None,numpy=np.__version__,python=sys.version,
        modules=modules()))
    print(d,digest(d/"summary.json"))


if __name__ == "__main__":
    main()
