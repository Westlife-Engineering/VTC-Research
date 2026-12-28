"""DScale5. Select against DScale3-new-672, then audit and compare released endpoints."""
import argparse
import ast
import csv
import gzip
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

from . import fit_choice as fc, fit_probe as fp, fit_read as fr, rate_grid as rg, rate_probe as rp
from . import large_fork as lf, large_probe as lp, scale_choice as sc, scale_probe as sp
from .large_probe import ARMS, NETS, STEPS, read
from .locks import ROOT, digest
from .records import new
from .scale_choice import weights_of
from .score_io import check, unique_keys
from .view_choice import jobs

BASE = "new"
FIXED = (1056, 1152)
PAIRS = (("newnormal","camera"), ("camera","replay"), ("newnormal","replay"))
RECEIPT = "large_choices.json"
OUTPUTS = {RECEIPT,"branches.json","sources.csv","comparisons.csv","metrics.csv","cost.csv",
           "training.csv","exposure.csv","grid.csv","decisions.csv"}


def resolve(a,m,t):
    check(a in NETS and m in ARMS and type(t) is int and t in STEPS, "large cell")
    return a, BASE if t == lf.FORK else m, t


def candidates():
    return sorted({resolve(a,m,t) for a in NETS for m in ARMS for t in STEPS})


def choose(data,w):
    check(set(data) == set(candidates()), "incomplete selection grid")
    grid, decisions = [], []
    for a in NETS:
        for m in ARMS:
            losses = np.stack([data[resolve(a,m,t)]["ce"] for t in STEPS])
            best, _, freq, _, gap = fc.select(losses,w)
            for i,t in enumerate(STEPS):
                lo,hi = fc.ci(gap[:,i])
                row = dict(arch=a, mode=m, step=t, selected=int(i==best), ce=float(losses[i].mean()),
                           frequency=float(freq[i]), gap=float((losses[i]-losses[best]).mean()), lo=lo, hi=hi)
                grid.append(row)
                if i == best:
                    decisions.append(row)
    return grid, decisions


def endpoints(decisions):
    cells = {(a,m,str(t)):resolve(a,m,t) for a in NETS for m in ARMS for t in FIXED}
    for a in NETS:
        cells[a,BASE,str(lf.FORK)] = (a,BASE,lf.FORK)
    check([(r["arch"],r["mode"]) for r in decisions] == [(a,m) for a in NETS for m in ARMS],
          "incomplete or duplicate decisions")
    for r in decisions:
        a,m = r["arch"],r["mode"]
        check(r["selected"] == 1, "unselected decision")
        cells[a,m,"chosen"] = resolve(a,m,r["step"])
    return cells


def release(decisions,refs,scale):
    check(set(refs) == set(candidates()) and all(re.fullmatch("[a-f0-9]{64}",h) for h in refs.values()),
          "missing candidate weights")
    for a in NETS:
        k = a,BASE,lf.FORK
        check([*k,refs[k]] in scale["candidate_weights"], "DScale3 control weights")
    required = sorted(set(endpoints(decisions).values()))
    todo = {lp.plan("recheck",*k)["label"]:refs[k] for k in required if k[1] != BASE}
    return dict(required=[list(k) for k in required], evaluations=todo,
                selected_weights=[[*k,refs[k]] for k in required])


def contrasts(values,policies):
    for z in policies:
        diff = {}
        for a in NETS:
            for m,n in PAIRS + tuple((m,BASE) for m in ARMS):
                name = m+"_minus_"+n
                left = values[a,n,str(lf.FORK) if n == BASE else z]
                right = values[a,m,z]
                yield a,name,z,left,right
                diff[a,name] = right-left
        for m in ARMS:
            yield "t320-m512",m,z,values["m512",m,z],values["t320",m,z]
        for a,name in diff:
            if a == "m512":
                yield "interaction",name,z,diff[a,name],diff["t320",name]


def auc_draws(rows,score,w):
    """Aggregate all tie-adjusted positive/negative pairs by product before paired draws."""
    pos = np.array([r["visibility"]=="visible" for r in rows])
    names,first,idx = np.unique([r["category"] for r in rows],return_index=True,return_inverse=True)
    count = len(names)
    weights = w[:,first]
    check(np.array_equal(weights[:,idx],w), "unequal object weights within product")
    pair = idx[pos,None]*count + idx[~pos]
    wins = (score[pos,None] > score[~pos]) + .5*(score[pos,None] == score[~pos])
    totals = np.bincount(pair.ravel(),wins.ravel(),minlength=count**2).reshape(count,count)
    denom = w[:,pos].sum(1)*w[:,~pos].sum(1)
    check((denom>0).all(), "undefined AUROC draw")
    return np.r_[fc.auroc(pos,score), ((weights@totals)*weights).sum(1)/denom]


def paired(data,rows,decisions,weights,*,selection=False):
    cells = endpoints(decisions)
    steps = STEPS[1:] if selection else FIXED
    policies = tuple(map(str,steps))+("chosen",)
    cells.update({(a,m,str(t)):(a,m,t) for a in NETS for m in ARMS for t in steps})
    check(set(data) == set(cells.values()), "unexpected comparisons")
    state = np.asarray([r["visibility"] for r in rows])
    metrics = (("ce","all"), ("vis_ce","all"), ("type_ce","all"), ("loc_ce","all"),
               ("hit","all"), ("brier","all"), ("singles","visible"), ("joint_strict","visible"),
               ("type_hit","visible"), ("loc_hit","visible"), ("auroc","all"))
    metrics += tuple((f,s) for f in ("ce","vis_alarm") for s in ("normal","invisible","visible"))
    out = []
    for field,subset in metrics:
        keep = state == subset if subset != "all" else np.ones(len(rows),bool)
        w = weights[:,keep]
        check(keep.any() and (w.sum(axis=1)>0).all(), "empty product draw")
        w = w/w.sum(axis=1,keepdims=True)
        if field == "auroc":
            scores = {k:auc_draws(rows,v["vis_score"],w) for k,v in data.items()}
            values = {k:scores[v] for k,v in cells.items()}
        else:
            values = {k:data[v][field][keep] for k,v in cells.items()}
        for a,name,z,left,right in contrasts(values,policies):
            delta = right-left
            if field == "auroc":
                before,after,center = left[0],right[0],delta[0]
                lo,hi = fc.ci(delta[1:])
            else:
                before,after,center = left.mean(),right.mean(),delta.mean()
                lo,hi = fc.ci(w@delta)
            binary = subset != "all" and field != "ce" and a != "interaction"
            out.append(dict(arch=a, contrast=name, policy=z, metric=field, subset=subset, n=int(keep.sum()),
                            before=float(before), after=float(after), delta=float(center), lo=lo, hi=hi,
                            draws=len(w), up=int((delta>0).sum()) if binary else None,
                            down=int((delta<0).sum()) if binary else None))
    return out


def modules():
    return dict(sc.modules(), **{m:digest(Path(__file__).with_name(m+".py")) for m in
            ("large_choice","large_probe","large_fork","view_choice","supervision_ledger","fit_training")})


def audit_receipt(path,scale_path=None):
    lp.prereg()
    d = path.parent
    check(path.name == RECEIPT and d.parent == ROOT/"scores" and path.resolve() == path, "choice location")
    report,c = read(d/"summary.json"),read(path)
    outputs = report["outputs"]
    check(report["stage"] == "select" and report["version"] == c["version"] == lp.VERSION
          and report["choice"] is None and report["modules"] == modules()
          and report["seed"] == fc.SEED and report["draws"] == fc.DRAWS
          and set(outputs) == OUTPUTS and all((d/f).resolve() == d/f and digest(d/f) == h
                                             for f,h in outputs.items()), "large selection files")
    scale_file = Path(c["scale"])
    check(scale_path is None or scale_file == scale_path, "different scale receipt")
    scale = sc.audit_receipt(scale_file)
    check(digest(scale_file) == report["scale"] == c["scale_choices"]
          and c["preregistration"] == lp.PLAN_SHA and c["panels"] == fp.LOCK
          and c["anchor"] == rp.ANCHOR_SHA and c["branches"] == outputs["branches.json"], "selection locks")
    grid = c["grid"]
    check([(r["arch"],r["mode"],r["step"]) for r in grid] ==
          [(a,m,t) for a in NETS for m in ARMS for t in STEPS]
          and all(math.isfinite(r["ce"]) and r["ce"] >= 0 for r in grid), "candidate order")
    n = len(STEPS)
    winners = [min(grid[i:i+n],key=lambda r:r["ce"]) for i in range(0,len(grid),n)]
    check(winners == c["decisions"] == [r for r in grid if r["selected"]], "selection or tie order")
    refs = {(a,m,t):h for a,m,t,h in c["candidate_weights"]}
    check(len(refs) == len(c["candidate_weights"])
          and all(c[k] == v for k,v in release(winners,refs,scale).items()), "unexpected recheck list")
    return c


def branches(path,scale):
    """Only audit the two DScale3-new parents and the six requested extensions."""
    prior = read(path.parent/"branches.json")
    audits,points,shared,exposure = {},{},{},[]
    for a in NETS:
        label = f"DScale3-new-{a}"
        old = prior[label]
        audits[label] = old
        p = old["evidence"]["checkpoints"][str(lf.FORK)]
        check(p["candidate"] and [a,BASE,lf.FORK,p["file"]] in scale["candidate_weights"],
              "DScale3 candidate lock")
        points[a,BASE,lf.FORK] = p
        exposure.append(dict(arch=a,mode=BASE,step=lf.FORK,parent_step_s=old["summary"]["full_step_s"],
                             added_step_s=0.,**old["evidence"]["full_exposure"]))
    names = [f"DScale5-{m}-{a}" for a in NETS for m in ARMS]
    for name,d in zip(names,jobs(names),strict=True):
        summary,evidence,history,*_ = lf.audit(d)
        _,m,a = name.split("-")
        lf.fit.expect(summary,label=name,arch=a,steps=480,full_steps=1152,events=3840,questions=11520,
                      measured_changes=480,nonzero_lr=480,full_nonzero_lr=1152)
        p = points[a,BASE,lf.FORK]
        lf.fit.expect(evidence["prefix"],parent=p["run"],checkpoint=p["file"],weights=p["model"],
                      actual=prior[f"DScale3-new-{a}"]["evidence"]["full_exposure"])
        for t in STEPS[1:]:
            point = evidence["checkpoints"][t]
            check(point["candidate"] and point["run"] in {s["run"] for s in evidence["segments"]
                  if s["first"]<=t<=s["last"]}, "wrong candidate or segment")
            points[a,m,t] = point
            ledger = evidence["prefixes"][t]
            fr.stable(shared,(m,t),ledger["input_trace"])
            exposure.append(dict(arch=a,mode=m,step=t,parent_step_s=sum(v["seconds"] for v in history[:lf.FORK]),
                                 added_step_s=sum(v["seconds"] for v in history[lf.FORK:t]),**ledger))
        audits[name] = dict(summary=summary,evidence=evidence)
        print(name,"training verified",flush=True)
    return audits,points,exposure


def source(c,locks):
    sc.source(c,locks)
    src = Path(c["source_dir"])
    hashes = read(src/"sha256.json")
    for name in ("large_probe","large_fork"):
        file = f"lt/{name}.py"
        check(digest(src/file) == hashes[file] == digest(Path(__file__).with_name(name+".py")),
              "changed source "+name)
    for name in ("scale_probe","large_probe"):
        nodes = ast.parse((src/f"lt/{name}.py").read_text()).body
        for symbol in ("check_lock","evaluate"):
            node, = (n for n in nodes if getattr(n,"name",None) == symbol)
            fr.stable(locks,symbol,ast.dump(node))


def parse(d,stage,key,locks,choice,point):
    # Seed layout locks from DScale3-new-672 itself. No A6 or other DScale3
    # prediction files are necessary, even on the recheck path.
    a,m,t = key
    probe = sp if m == BASE else lp
    c,_ = fr.receipt(d,"eval")
    check(all(c[k] == v for k,v in probe.plan(stage,*key).items())
          and c.get("fit_choice") == (str(choice) if choice else None), "job or choice")
    (sc.source if m == BASE else source)(c,locks)
    init = Path(c["init"])
    result = read(d/"result.json")
    check(init.parent.name == point["run"] and c["init_sha256"] == point["file"]
          and result["weights"] == point["model"] and result["checkpoint"] == t
          and result["fit_probe"] == probe.VERSION, "checkpoint provenance")
    check(c["manifests"] == rp.expected(stage), "noncanonical manifests")
    rows = []
    for file,h in c["manifests"].items():
        group,actual = fr.manifest(Path(file).stem)
        check(actual == h, "manifest digest")
        rows.extend(group)
    tags = probe.check_lock(c,rows)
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
            check(m == BASE or row["view_id"] in locks, "missing parent layout")
            if m == BASE and panel == rp.ANCHOR:
                check(trace == fr.training(ROOT/"runs"/lf.st.ORIGINAL[a][0])[i], "training input drift")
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
                       weights=point["model"],config=digest(d/"config.json"),evidence=digest(d/"evidence.json"),
                       source_hash=c["source_hash"],stage=stage,arch=a,phase=m,step=t)


def control_sources(scale_path,scale):
    with (scale_path.parent/"sources.csv").open() as f:
        records = [dict(r,step=int(r["step"]),reused=int(r["reused"])) for r in csv.DictReader(f)]
    check(fr.sha(records) == scale["provenance"], "changed DScale3 selection provenance")
    return [r for r in records if r["mode"] == BASE and r["step"] == lf.FORK]


def collect(scale_path,scale,points,locks,choice=None):
    stage = "recheck" if choice else "select"
    if choice:
        keys = [tuple(k) for k in audit_receipt(choice,scale_path)["required"]]
    else:
        keys = candidates()
        prior = control_sources(scale_path,scale)
        fixed,h = fr.manifest(rp.ANCHOR)
        warm,base = fr.manifest("warm")
        check(h == rp.ANCHOR_SHA and base == fp.DATA["warm"][1] and fixed == warm[:192], "warm anchor")
    keys.sort(key=lambda k:k[1] != BASE)
    names = [(sp if m == BASE else lp).plan(stage,a,m,t)["label"] for a,m,t in keys]
    data,sources,anchor,cost = {},[],[],[]
    for k,d in zip(keys,jobs(names),strict=True):
        a,m,t = k
        receipt = scale_path if choice and m == BASE else choice
        arrays,meta = parse(d,stage,k,locks,receipt,points[k])
        data[k] = arrays[fp.HOLD[stage]]
        if m == BASE:
            check([*k,meta["checkpoint_sha256"]] in scale["candidate_weights"], "control weights")
            if not choice:
                row, = (r for r in scale["grid"] if (r["arch"],r["mode"],r["step"]) == k)
                check(dict(meta,mode=m,reused=0) in prior and float(data[k]["ce"].mean()) == row["ce"],
                      "DScale3 672 selection cache drift")
        if not choice:
            anchor.append(rg.anchor(arrays,*k))
        sources.append(dict(meta,mode=m,reused=int(m == BASE)))
        result = read(d/"result.json")
        cost.append(dict(label=meta["label"],run=d.name,reused=int(m == BASE),
                         process_s=read(d/"exit.json")["seconds"],**{f:result[f] for f in
                         ("items","predictions","wall_s","peak_bytes","cache_hits","cache_writes")}))
        print(meta["label"],d.name,"verified",flush=True)
    return data,sources,anchor,cost


def selection(scale_path,scale,data,sources,w,branch_hash):
    grid,decisions = choose(data,w)
    refs = weights_of(sources)
    check(len(refs) == len(sources), "duplicate sources")
    return dict(version=lp.VERSION,panels=fp.LOCK,anchor=rp.ANCHOR_SHA,preregistration=lp.PLAN_SHA,
                scale=str(scale_path),scale_choices=digest(scale_path),grid=grid,decisions=decisions,
                provenance=fr.sha(sources),branches=branch_hash,
                candidate_weights=[[*k,refs[k]] for k in sorted(refs)],**release(decisions,refs,scale))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--recheck",type=Path)
    args = parser.parse_args()
    d = args.out
    check(__debug__ and d.parent == ROOT/"scores" and d.resolve() == d and not d.exists(), "fresh output")
    lp.prereg()
    scale = sc.audit_receipt(args.scale)
    if args.recheck:
        receipt = audit_receipt(args.recheck,args.scale)
    stage = "recheck" if args.recheck else "select"
    audits,points,exposure = branches(args.scale,scale)
    locks = {}
    data,sources,train,cost = collect(args.scale,scale,points,locks)
    rows,w = sc.cohort("select")
    d.mkdir()
    new(d/"branches.json",audits)
    chosen = selection(args.scale,scale,data,sources,w,digest(d/"branches.json"))
    if args.recheck:
        check(chosen == receipt, "selection replay mismatch")
        data,sources,_,cost = collect(args.scale,scale,points,locks,args.recheck)
        check(weights_of(sources) == {(a,m,t):h for a,m,t,h in receipt["selected_weights"]},
              "recheck weights changed")
        rows,w = sc.cohort(stage)
    else:
        new(d/RECEIPT,chosen)
        fc.save(d,"decisions",chosen["decisions"])
        fc.save(d,"grid",chosen["grid"])
        fc.save(d,"training",train)
        fc.save(d,"exposure",exposure)
    metrics = [dict(arch=a,mode=m,step=t,**fc.line(rows,arr,fp.HOLD[stage],"all"))
               for (a,m,t),arr in data.items()]
    fc.save(d,"metrics",metrics)
    fc.save(d,"sources",sources)
    fc.save(d,"cost",cost)
    fc.save(d,"comparisons",paired(data,rows,chosen["decisions"],w,selection=not args.recheck))
    new(d/"summary.json",dict(outputs={f.name:digest(f) for f in d.iterdir()},stage=stage,
        version=lp.VERSION,command=sys.argv,scale=chosen["scale_choices"],seed=fc.SEED,draws=fc.DRAWS,
        choice=digest(args.recheck) if args.recheck else None,numpy=np.__version__,python=sys.version,
        modules=modules()))
    print(d,digest(d/"summary.json"))


if __name__ == "__main__":
    main()
