"""A10. Freeze ten independent CE minima, then compare the released gradients."""
import argparse
import ast
import csv
from pathlib import Path
import re
import sys
import time
from unittest.mock import patch

import numpy as np

from . import fit_choice as fc, fit_null as fn, fit_probe as fp, fit_read as fr, fit_recall as recall
from . import gradient_probe as gp, null_gradient as ng, rate_grid as rg, rate_probe as rp, scale_choice as sc
from .gradient_probe import MODES, NETS, STEPS, read
from .locks import ROOT, digest
from .records import new
from .scale_choice import BASE, weights_of
from .score_io import check, read_jsonl
from .view_choice import jobs

A6_SUMMARY = "d9078d76ec29dda9942f709f335300b21177c5c247fe5e42427e2f6a4e7649be"
RECEIPT = "gradient_choices.json"
OUTPUTS = {RECEIPT, "branches.json", "sources.csv", "training.csv", "grid.csv", "decisions.csv",
           "metrics.csv", "points.csv", "comparisons.csv"}
ARMS = (BASE, *MODES)
PAIRS = tuple((m, BASE) for m in MODES) + (("matched_negative", "negative"),)
INTERACTION = "both_minus_positive_minus_negative_plus_original"


def candidates():
    return [(a,m,t) for a in NETS for m in ARMS for t in STEPS]


def choose(data, weights):
    check(set(data) == set(candidates()), "incomplete gradient selection")
    grid = []
    for a in NETS:
        for m in ARMS:
            loss = np.stack([data[a,m,t]["ce"] for t in STEPS])
            i, _, freq, _, gap = fc.select(loss, weights)
            check(m != BASE or STEPS[i] == 384, "A6 minimum changed on four steps")
            for j,t in enumerate(STEPS):
                lo,hi = fc.ci(gap[:,j])
                grid.append(dict(arch=a,mode=m,step=t,selected=int(i==j),ce=float(loss[j].mean()),
                                 frequency=float(freq[j]),gap=float((loss[j]-loss[i]).mean()),lo=lo,hi=hi))
    return grid, [r for r in grid if r["selected"]]


def endpoints(decisions):
    check([(r["arch"],r["mode"]) for r in decisions] == [(a,m) for a in NETS for m in ARMS],
          "missing or duplicate decision")
    cells = {}
    for r in decisions:
        a,m,t = r["arch"],r["mode"],r["step"]
        check(r["selected"] == 1 and type(t) is int and t in STEPS
              and (m != BASE or t == 384), "invalid choice")
        cells[a,m,"384"] = (a,m,384)
        cells[a,m,"selected"] = (a,m,t)
    return cells


def release(decisions, refs):
    check(set(refs) == set(candidates()) and all(re.fullmatch("[a-f0-9]{64}",v) for v in refs.values()),
          "candidate weights")
    required = sorted(set(endpoints(decisions).values()))
    todo = {gp.plan("recheck",*k)["label"]:refs[k] for k in required if k[1] != BASE}
    return dict(required=[list(k) for k in required], evaluations=todo,
                selected_weights=[[*k,refs[k]] for k in required])


def modules():
    return {name:digest(Path(__file__).with_name(name+".py")) for name in
            ("gradient_choice","gradient_probe","null_gradient","fit_training","fit_choice","fit_probe",
             "fit_read","fit_null","fit_recall","rate_probe","rate_grid","scale_probe","scale_choice",
             "view_choice","score_io","continuation")}


def locked_a6(d):
    check(d.parent == ROOT/"scores" and d.resolve() == d and digest(d/"summary.json") == A6_SUMMARY
          and digest(d/"choices.json") == fn.CHOICE, "A6 selection")
    c = rg.load_a6(d)
    for a in NETS:
        k = rg.old_key(a,384)
        check(list(k) in c["needed"] and fp.plan("recheck",*k)["label"] in c["evaluations"],
              "A6 original endpoint absent")
    return c


def selection(a6, data, sources, weights, branch_hash):
    grid,decisions = choose(data,weights)
    refs = weights_of(sources)
    return dict(version=gp.VERSION, panels=fp.LOCK, anchor=rp.ANCHOR_SHA,
                preregistration=gp.PLAN_SHA, training=gp.TRAIN_SHA, branches=branch_hash,
                a6=str(a6), a6_choices=fn.CHOICE, a6_summary=A6_SUMMARY,
                provenance=fr.sha(sources), grid=grid, decisions=decisions,
                candidate_weights=[[*k,refs[k]] for k in candidates()], **release(decisions,refs))


def audit_receipt(path, a6=None):
    gp.prereg()
    d = path.parent
    check(path.name == RECEIPT and d.parent == ROOT/"scores" and path.resolve() == path, "receipt location")
    report, c = read(d/"summary.json"), read(path)
    outputs = report["outputs"]
    check(report["stage"] == "select" and report["version"] == c["version"] == gp.VERSION
          and report["choice"] is None and report["a6_recheck"] is None and report["modules"] == modules()
          and report["seed"] == fc.SEED and report["draws"] == fc.DRAWS
          and report["panel"] == fp.LOCK["a6_select"] and report["preregistration"] == gp.PLAN_SHA
          and report["training"] == gp.TRAIN_SHA
          and set(outputs) == OUTPUTS
          and all((d/f).resolve() == d/f and digest(d/f) == h for f,h in outputs.items()), "selection files")
    base = Path(c["a6"])
    check((a6 is None or base == a6) and c["a6_summary"] == A6_SUMMARY
          and report["a6"] == c["a6_choices"] == fn.CHOICE and c["preregistration"] == gp.PLAN_SHA
          and c["training"] == gp.TRAIN_SHA and c["branches"] == outputs["branches.json"]
          and c["panels"] == fp.LOCK and c["anchor"] == rp.ANCHOR_SHA, "selection locks")
    base_choice = locked_a6(base)
    grid = c["grid"]
    check([(r["arch"],r["mode"],r["step"]) for r in grid] == candidates()
          and all(np.isfinite(r["ce"]) and r["ce"] >= 0 for r in grid), "selection grid")
    n = len(STEPS)
    winners = [min(grid[i:i+n],key=lambda r:r["ce"]) for i in range(0,len(grid),n)]
    check(winners == c["decisions"] == [r for r in grid if r["selected"]], "selection or tie order")
    refs = {(a,m,t):h for a,m,t,h in c["candidate_weights"]}
    check(len(refs) == len(c["candidate_weights"])
          and all(c[k] == v for k,v in release(winners,refs).items()), "wrong recheck endpoints")
    with (d/"sources.csv").open() as f:
        sources = list(csv.DictReader(f))
    for row in sources:
        for field in ("step","reused","predictions"):
            row[field] = int(row[field])
        row["max_error"] = float(row["max_error"])
    check(len(sources) == len(refs) and weights_of(sources) == refs
          and fr.sha(sources) == c["provenance"], "selection provenance")
    for name,expected in (("grid",grid),("decisions",winners)):
        with (d/(name+".csv")).open() as f:
            check(list(csv.DictReader(f)) == [{k:str(v) for k,v in r.items()} for r in expected],
                  "choice table "+name)
    for a in NETS:
        check(refs[a,BASE,384] == base_choice["evaluations"][fp.plan("recheck",a,BASE,384)["label"]],
              "A6 baseline weight")
    return c


def branches():
    names = [f"A10-{m}-{a}" for a in NETS for m in MODES]
    audits, points, shared = {}, {}, {}
    for name,d in zip(names,jobs(names),strict=True):
        audit = ng.audit(d.name)
        _,m,a = name.split("-")
        check(audit["label"] == name and audit["arch"] == a and audit["mode"] == m
              and audit["steps"] == 384 and audit["baseline"] == ng.BASE[a]
              and sum(g["n"] for g in audit["gradients"].values()) == 9216, "gradient coverage")
        for field in ("stream","inputs"):
            fr.stable(shared,field,audit[field])
        for t in STEPS:
            point = audit["saved"][t]
            points[a,m,t] = dict(run=point["run"], file=point["file"], model=point["weights"])
        audits[name] = audit
        print(name,d.name,"training verified",flush=True)
    return audits, points


def new_run(d, stage, key, locks, choice, point):
    c = read(d/"config.json")
    check(c["manifests"] == rp.expected(stage) and c["fit_stage"] == stage, "noncanonical manifests")
    src = Path(c["source_dir"])
    hashes = read(src/"sha256.json")
    for name in ("gradient_probe","null_gradient","rate_probe","continuation"):
        file = "lt/"+name+".py"
        check(digest(src/file) == hashes[file] == digest(Path(__file__).with_name(name+".py")),
              "changed replay source "+name)
    # DScale3 validates the worker CE and the A6 numerical AST. Include the actual A7 replay too.
    nodes = ast.parse((src/"lt/rate_probe.py").read_text()).body
    node, = (n for n in nodes if getattr(n,"name",None) == "evaluate")
    fr.stable(locks,"evaluate",ast.dump(node))
    # Reuse all DScale3 per-question, layout, checkpoint and receipt checks.
    # Only study-specific admission, recipe and version differ. Single-process CPU reader.
    with patch.multiple(sc.sp, plan=gp.plan, check_lock=gp.check_lock, VERSION=gp.VERSION):
        return sc.new_run(d,stage,key,locks,choice,point)


def controls(a6, recheck=None):
    if recheck is None:
        with (a6/"sources.csv").open() as f:
            rows = list(csv.DictReader(f))
        check(fr.sha([dict(r,step=int(r["step"])) for r in rows]) == read(a6/"choices.json")["selection_sources"],
              "A6 selection source drift")
    else:
        check(digest(recheck) == fn.RECHECK, "A6 recheck receipt")
        _,_,rows = recall.frozen(a6/"choices.json",recheck)
    index = {r["label"]:r for r in rows}
    check(len(index) == len(rows), "duplicate A6 source")
    return index


def baseline(a6, stage, key, index, locks):
    a,_,t = key
    k = rg.old_key(a,t)
    src = index[fp.plan(stage,*k)["label"]]
    d = ROOT/"runs"/src["run"]
    check(d.resolve() == d and d.parent == ROOT/"runs" and src["stage"] == stage, "A6 source")
    path = a6/"choices.json" if stage == "recheck" else None
    arrays,meta = fr.parse(d,stage,*k,locks,path)
    check({name:str(v) for name,v in meta.items()} == src, "unmatched A6 run")
    # A1 supplied the shared 96-step file. The model digest must still equal the
    # independently saved A2/A6 original snapshot, even when the file bytes differ.
    check(digest(ng.TRAINING) == ng.LOCK, "baseline receipt")
    saved = read(ng.TRAINING)["runs"][ng.BASE[a]]["saved"][str(t)]
    check(meta["weights"] == saved["weights"] and (t == 96 or meta["checkpoint_sha256"] == saved["file"]),
          "original model mismatch")
    return arrays,meta


def decompose(d, tag, rows, data):
    files = []
    answers = (p for p in read_jsonl(d/"pred.jsonl",files) if p["panel"] == tag)
    parts,error = fn.decompose(rows,answers,data)
    check(files[0]["sha256"] == fr.receipt(d,"eval")[1]["pred.jsonl"]["sha256"], "prediction changed")
    return parts,dict(prediction_sha256=files[0]["sha256"],predictions=files[0]["rows"],max_error=error)


def collect(a6, points, locks, rows, choice=None, a6_recheck=None):
    check((choice is None) == (a6_recheck is None), "mixed stages")
    stage = "recheck" if choice else "select"
    tag = fp.HOLD[stage]
    keys = [tuple(k) for k in audit_receipt(choice,a6)["required"]] if choice else candidates()
    index = controls(a6,a6_recheck)
    fresh = [k for k in keys if k[1] != BASE]
    dirs = dict(zip(fresh,jobs([gp.plan(stage,*k)["label"] for k in fresh]),strict=True))
    data, sources, train, parts = {}, [], [], {}
    for k in sorted(keys,key=lambda k:k[1] != BASE):
        a,m,t = k
        if m == BASE:
            arrays,meta = baseline(a6,stage,k,index,locks)
        else:
            arrays,meta = new_run(dirs[k],stage,k,locks,choice,points[k])
        if not choice:
            train.append(rg.anchor(arrays,*k))
        data[k] = arrays[tag]
        parts[k],audit = decompose(ROOT/"runs"/meta["run"],tag,rows,data[k])
        sources.append(dict(meta,mode=m,reused=int(m == BASE),**audit))
        print(meta["label"],meta["run"],"verified",flush=True)
    return data,sources,train,parts


def cohort(stage):
    rows,weights = sc.cohort(stage)
    w = recall.product_counts([r["category"] for r in rows])
    check(len(w) == fc.DRAWS+1 and np.array_equal(weights,w[1:]/len(rows)), "paired product draws")
    return rows, w


def estimates(y, data, parts, w):
    """Retain raw paired indicators beside the point and product replicates."""
    check(w.shape[1] == len(y) and np.all(w[0] == 1) and parts.shape == (len(y),len(fn.FIELDS)),
          "panel dimensions")
    stats = {k:(v,None) for k,v in fn.estimates(parts,y,w).items()}
    visible = y == "visible"
    score = data["vis_score"]
    check(np.isfinite(score).all() and np.isin(y,("normal","invisible","visible")).all(), "panel values")
    auc = recall.auc(score,visible,~visible,w)
    check(np.isclose(auc[0],fc.auroc(visible,score)), "AUROC mismatch")
    stats["all","auroc"] = auc,None
    values = dict(data)
    for f in ("type","loc"):
        values[f+"_null"] = 1.-data[f+"_alarm"]-data[f+"_invalid"]
    for subset in ("all","visible","normal","invisible"):
        idx = np.ones(len(y),bool) if subset == "all" else y == subset
        weights = w[:,idx].astype(float)
        weights /= weights.sum(1,keepdims=True)
        check(np.allclose(weights@data["ce"][idx],stats[subset,"ce"][0],rtol=0,atol=fn.TOL),
              "draw CE mismatch")
        binary = ["singles","vis_alarm","type_alarm","loc_alarm","vis_invalid","type_invalid","loc_invalid"]
        if subset == "visible":
            binary += ["type_null","loc_null","type_hit","loc_hit","type_strict","loc_strict","joint_strict"]
        for field in binary + ["hit","invalid"]:
            x = values[field][idx].astype(float)
            if field in binary:
                check(np.isin(x,(0,1)).all(), "nonbinary answer")
            stats[subset,field] = weights@x,x if field in binary else None
    return stats


def differences(cells, policy):
    """Yield after minus before, with one signed pair per interaction component."""
    for m,n in PAIRS + (("both","positive"),):
        name = INTERACTION if m == "both" and n == "positive" else m+"_minus_"+n
        by_arch = {}
        for a in NETS:
            after, before = (cells[a,m,policy],), (cells[a,n,policy],)
            if name == INTERACTION:
                after = (cells[a,"both",policy],cells[a,"positive",policy])
                before = (cells[a,"negative",policy],cells[a,BASE,policy])
            by_arch[a] = after+before
            yield a,name,after,before
        yield "t320-m512",name,by_arch["t320"],by_arch["m512"]


def comparisons(stats, y, decisions):
    cells = endpoints(decisions)
    check(set(cells.values()) <= set(stats), "unscored endpoint")
    for policy in ("384","selected"):
        for arch,name,after,before in differences(cells,policy):
            for subset,metric in stats[after[0]]:
                n = len(y) if subset == "all" else int((y == subset).sum())

                def value(keys):
                    parts = [stats[k][subset,metric][0] for k in keys]
                    if len(keys) == 1:
                        return parts[0]
                    if len(keys) == 2:
                        return parts[0]-parts[1]
                    return (parts[0]-parts[1])-(parts[2]-parts[3])

                left,right = value(before),value(after)
                delta = right-left
                lo,hi,draws = recall.interval(delta)
                up = down = None
                if len(after) == 1:
                    x,z = [stats[k][subset,metric][1] for k in (before[0],after[0])]
                    if x is not None:
                        up,down = int((z>x).sum()),int((z<x).sum())
                        check(len(x) == len(z) == n and abs(delta[0]-(up-down)/n) <= fn.TOL,
                              "transition accounting")
                yield dict(policy=policy,arch=arch,contrast=name,subset=subset,metric=metric,n=n,
                           steps="/".join(str(k[2]) for k in after+before),before=left[0],after=right[0],
                           delta=delta[0],lo=lo,hi=hi,draws=draws,up=up,down=down)


def tables(d, stage, rows, data, parts, w, decisions):
    y = np.asarray([r["visibility"] for r in rows])
    metrics,stats,points = [],{},[]
    for k,arr in data.items():
        a,m,t = k
        header = dict(arch=a,mode=m,step=t)
        metrics.append(dict(header,**fc.line(rows,arr,fp.HOLD[stage],"all")))
        stats[k] = estimates(y,arr,parts[k],w)
        for (subset,metric),(values,bits) in stats[k].items():
            n = len(y) if subset == "all" else int((y == subset).sum())
            lo,hi,draws = recall.interval(values)
            points.append(dict(header,subset=subset,metric=metric,n=n,mean=values[0],lo=lo,hi=hi,
                               draws=draws,count=int(bits.sum()) if bits is not None else None))
    effects = list(comparisons(stats,y,decisions))
    check(all(r["draws"] == len(w)-1 for r in points+effects), "incomplete product draws")
    fc.save(d,"metrics",metrics)
    fc.save(d,"points",points)
    fc.save(d,"comparisons",effects)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a6",type=Path,required=True,help="A6 frozen selection directory")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--recheck",type=Path,help="A10 frozen gradient_choices.json")
    ap.add_argument("--a6-recheck",type=Path,help="A6 recheck summary.json, only after A10 selection")
    args = ap.parse_args()
    started = time.monotonic()
    d = args.out
    check(__debug__ and d.parent == ROOT/"scores" and d.resolve() == d and not d.exists(), "fresh output")
    check((args.recheck is None) == (args.a6_recheck is None), "both recheck receipts required")
    gp.prereg()
    locked_a6(args.a6)
    if args.recheck:
        frozen = audit_receipt(args.recheck,args.a6)
    stage = "recheck" if args.recheck else "select"
    audits,points = branches()
    locks = {}
    rows,w = cohort("select")
    data,sources,train,parts = collect(args.a6,points,locks,rows)
    d.mkdir()
    new(d/"branches.json",audits)
    chosen = selection(args.a6,data,sources,w[1:]/len(rows),digest(d/"branches.json"))
    if args.recheck:
        check(chosen == frozen, "selection replay mismatch")
        seen = {r["group_id"] for r in rows}
        rows,w = cohort(stage)
        check(not seen.intersection(r["group_id"] for r in rows), "selection leakage")
        data,sources,_,parts = collect(args.a6,points,locks,rows,args.recheck,args.a6_recheck)
        check(weights_of(sources) == {(a,m,t):h for a,m,t,h in frozen["selected_weights"]},
              "changed recheck weights")
    else:
        new(d/RECEIPT,chosen)
        for name in ("grid","decisions"):
            fc.save(d,name,chosen[name])
        fc.save(d,"training",train)
    fc.save(d,"sources",sources)
    tables(d,stage,rows,data,parts,w,chosen["decisions"])
    new(d/"summary.json",dict(stage=stage, version=gp.VERSION, command=sys.orig_argv, modules=modules(),
        choice=digest(args.recheck) if args.recheck else None, a6=fn.CHOICE,
        a6_recheck=digest(args.a6_recheck) if args.a6_recheck else None,
        preregistration=gp.PLAN_SHA, training=gp.TRAIN_SHA, panel=fp.LOCK[fp.HOLD[stage]],
        seed=fc.SEED, draws=fc.DRAWS, tolerance=fn.TOL, max_error=max(r["max_error"] for r in sources),
        numpy=np.__version__, python=sys.version, elapsed=time.monotonic()-started,
        outputs={f.name:digest(f) for f in sorted(d.iterdir())}))
    print(d,digest(d/"summary.json"))


if __name__ == "__main__":
    main()
