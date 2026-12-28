"""A12. Two independent nine-way searches per network, then frozen paired replay."""
import argparse
import csv
from functools import lru_cache
import os
from pathlib import Path
import re
import sys
import time
from types import FunctionType, SimpleNamespace

import numpy as np
import torch

from . import fit_choice as fc, fit_probe as fp, fit_read as fr, gradient_choice as gc
from . import peak_probe as pp, pretrain_summary, rate_grid as rg, rate_probe as rp, schedule_choice as sc
from .locks import ROOT, digest
from .peak_probe import MODES, NETS, SCHEDULES, STEPS, read
from .records import new
from .score_io import check
from .view_choice import jobs

RECEIPT = "peak_choices.json"
PRIOR = {"A6":"choices.json", "A7":"rate_choices.json", "A8":"schedule_choices.json"}
TABLES = {"sources.csv","grid.csv","decisions.csv","metrics.csv","training.csv"}
OPTIONS = tuple((m,t) for t in STEPS for m in MODES)


def candidates():
    return [(a,s,m,t) for a in NETS for s in SCHEDULES for m,t in OPTIONS]


def key(row):
    return row["arch"],row["schedule"],row["mode"],row["step"]


def choose(data, weights):
    check(set(data) == set(candidates()) and OPTIONS == rg.ALL, "incomplete peak grid")
    grid = []
    for a in NETS:
        for s in SCHEDULES:
            loss = np.stack([data[a,s,m,t]["ce"] for m,t in OPTIONS])
            i,_,freq,_,gap = fc.select(loss,weights)
            for j,(m,t) in enumerate(OPTIONS):
                lo,hi = fc.ci(gap[:,j])
                grid.append(dict(arch=a,schedule=s,mode=m,step=t,lr=rp.RATES[m],selected=int(i==j),
                     ce=float(loss[j].mean()),frequency=float(freq[j]),gap=float((loss[j]-loss[i]).mean()),
                     lo=lo,hi=hi,step_boundary=int(t in (96,384)),rate_boundary=int(m!="base")))
    return grid,[r for r in grid if r["selected"]]


def endpoints(decisions):
    check([(r["arch"],r["schedule"]) for r in decisions] == [(a,s) for a in NETS for s in SCHEDULES],
          "missing or duplicate peak decisions")
    cells = {(a,s,m):(a,s,m,384) for a in NETS for s in SCHEDULES for m in MODES}
    for row in decisions:
        a,s,m,t = key(row)
        check(row["selected"] == 1 and type(t) is int and (m,t) in OPTIONS, "invalid decision")
        cells[a,s,"nine"] = key(row)
    return cells


def previous(paths):
    """Accept only previous selection receipts. Never discover a recheck by scanning outputs."""
    check(set(paths) == set(PRIOR), "selection paths")
    for study,path in paths.items():
        check(path.parent.parent == ROOT/"scores" and path.name == PRIOR[study] and path.resolve() == path,
              "selection location")
        if study == "A6":
            continue
        name,_ = rp.policy("slow" if study == "A7" else "warm_cosine")
        report = read(path.parent/"summary.json")
        check(name == path.name and report["stage"] == "select" and report["choice"] is None
              and report["seed"] == fc.SEED and report["draws"] == fc.DRAWS
              and set(report["outputs"]) == TABLES | {name}
              and all((path.parent/f).resolve() == path.parent/f for f in report["outputs"]),
              "prior selection outputs")
        names = {"fit_probe","fit_choice","fit_read","rate_probe","rate_grid"}
        if study == "A8":
            names.add("schedule_choice")
        current = modules()
        check(report["modules"] == {m:current[m] for m in names}, "prior scoring code")
    base = paths["A6"].parent
    prior = dict(A6=gc.locked_a6(base), A7=rg.verify_choices(paths["A7"],base),
                 A8=sc.audit_receipt(paths["A8"],base))
    check(prior["A7"]["training_grid"] == rp.TRAIN_SHA, "A7 training grid")
    for study,path in paths.items():
        check(read(path) == prior[study], "ambiguous selection JSON")
    return prior


def locks_for(paths):
    return {s:dict(path=str(p),choice=digest(p),summary=digest(p.parent/"summary.json"))
            for s,p in paths.items()}


def job(stage,k,prior):
    """Map the physical evaluation to one label using only released candidate lists."""
    a,s,m,t = k
    if s == "constant":
        if rg.reusable(a,m,t,stage,prior["A6"]):
            return "A6",fp.plan(stage,*rg.old_key(a,t))["label"]
        if stage == "select" or [a,m,t] in prior["A7"]["required"]:
            return "A7",rp.plan(stage,a,m,t)["label"]
    elif m == "base" and (stage == "select" or [a,s,t] in prior["A8"]["required"]):
        return "A8",rp.plan(stage,a,s,t)["label"]
    return "A12",pp.plan(stage,*k)["label"]


def release(decisions, refs, prior):
    check(set(refs) == set(candidates()) and all(re.fullmatch("[a-f0-9]{64}",v) for v in refs.values()),
          "candidate weights")
    # Previous choices may release a checkpoint via A6 even if there is no new
    # A7/A8 evaluation. Bind all overlapping selected files to this replay.
    for study in ("A7","A8"):
        saved = prior[study]["selected_weights"]
        check([row[:3] for row in saved] == [k for k in prior[study]["required"] if k[2]],
              "prior selected weights")
        for a,m,t,h in saved:
            if study == "A7":
                k = a,"constant",m,t
            else:
                k = a,"constant" if m == "historic" else m,"base",t
            if k in refs:
                check(refs[k] == h, "prior selected weight mismatch")
    required = sorted(set(endpoints(decisions).values()))
    pending, evaluations, reused = [],{},{}
    for r in decisions:
        a,s,m,t = key(r)
        if s == "constant":
            row, = [v for v in prior["A7"]["decisions"] if v["arch"] == a and v["policy"] == "nine"]
            check((m,t,r["lr"],r["ce"],r["frequency"]) ==
                  (row["mode"],row["step"],row["lr"],row["selection_ce"],row["frequency"]),
                  "A7 nine-way choice changed")
    for k in required:
        study,label = job("recheck",k,prior)
        if study == "A12":
            pending.append(list(k))
            evaluations[label] = refs[k]
        else:
            check(prior[study]["evaluations"].get(label) == refs[k], "released weight mismatch "+label)
            reused[label] = refs[k]
    check(len(pending) == len(evaluations) and len(reused)+len(pending) == len(required),
          "duplicate release")
    return dict(required=[list(k) for k in required], pending=pending, evaluations=evaluations,
                reused=reused, selected_weights=[[*k,refs[k]] for k in required])


def modules():
    return {m:digest(Path(__file__).with_name(m+".py")) for m in
            ("peak_probe","peak_choice","fit_read","fit_probe","fit_choice","rate_probe","rate_grid",
             "schedule_choice","gradient_choice","scale_choice","scale_probe","view_choice","fit_null",
             "fit_recall","score_io","continuation","pretrain_summary","rate_training","null_gradient")}


def selection(paths, prior, data, sources, weights):
    grid,decisions = choose(data,weights)
    refs = {key(r):r["checkpoint_sha256"] for r in sources}
    return dict(version=pp.VERSION, panels=fp.LOCK, anchor=rp.ANCHOR_SHA, prior=locks_for(paths),
                preregistration=pp.PLAN_SHA, training=pp.TRAIN_SHA, provenance=fr.sha(sources),
                grid=grid, decisions=decisions, candidate_weights=[[*k,refs[k]] for k in candidates()],
                **release(decisions,refs,prior))


def audit_receipt(path, paths=None):
    pp.prereg()
    d = path.parent
    check(path.name == RECEIPT and d.parent == ROOT/"scores" and path.resolve() == path, "receipt path")
    report,c = read(d/"summary.json"),read(path)
    outputs = report["outputs"]
    check(report["stage"] == "select" and report["version"] == c["version"] == pp.VERSION
          and report["choice"] is None and report["modules"] == modules()
          and report["seed"] == fc.SEED and report["draws"] == fc.DRAWS
          and report["panel"] == fp.LOCK["a6_select"] and c["panels"] == fp.LOCK
          and c["anchor"] == rp.ANCHOR_SHA and report["preregistration"] == c["preregistration"] == pp.PLAN_SHA
          and report["training"] == c["training"] == pp.TRAIN_SHA
          and set(outputs) == TABLES | {RECEIPT,"points.csv","cost.csv"}
          and all((d/f).resolve() == d/f and digest(d/f) == h for f,h in outputs.items()),
          "selection files")
    supplied = {s:Path(v["path"]) for s,v in c["prior"].items()}
    check(paths is None or paths == supplied, "different prior receipts")
    prior = previous(supplied)
    check(locks_for(supplied) == c["prior"] == report["prior"], "changed prior receipts")
    grid = c["grid"]
    check([key(r) for r in grid] == candidates() and all(type(r["step"]) is int
          and np.isfinite(r["ce"]) and r["ce"] >= 0 and r["lr"] == rp.RATES[r["mode"]]
          and 0 <= r["frequency"] <= 1 and r["selected"] in (0,1) for r in grid), "selection grid")
    n = len(OPTIONS)
    winners = [min(grid[i:i+n],key=lambda r:r["ce"]) for i in range(0,len(grid),n)]
    check(winners == c["decisions"] == [r for r in grid if r["selected"]], "selection or tie order")
    for name,expected in (("grid",grid),("decisions",winners)):
        with (d/(name+".csv")).open() as f:
            check(list(csv.DictReader(f)) == [{k:str(v) for k,v in r.items()} for r in expected],
                  "choice table "+name)
    with (d/"sources.csv").open() as f:
        sources = list(csv.DictReader(f))
    for r in sources:
        for field in ("step","reused","predictions"):
            r[field] = int(r[field])
        r["max_error"] = float(r["max_error"])
        check((r["study"],r["label"]) == job("select",key(r),prior) and r["stage"] == "select",
              "selection label")
    refs = {key(r):r["checkpoint_sha256"] for r in sources}
    check(len(refs) == len(sources) and c["candidate_weights"] == [[*k,refs[k]] for k in candidates()]
          and c["provenance"] == fr.sha(sources), "selection provenance")
    check(all(c[k] == v for k,v in release(winners,refs,prior).items()), "wrong peak recheck endpoints")
    return c


def source_index(paths, prior):
    index = {}
    for study,path in paths.items():
        with (path.parent/"sources.csv").open() as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            row["step"] = int(row["step"])
            if study != "A6":
                row["reused"] = int(row["reused"])
            label = row["label"]
            check(row["stage"] == "select" and (study,label) not in index, "prior source")
            index[study,label] = row
        field = "selection_sources" if study == "A6" else "provenance"
        check(fr.sha(rows) == prior[study][field], "prior sources changed")
    return index


def original_weights(a,t,meta):
    # The original 96-step evaluation used A1's shared prefix. Its serialized
    # file can differ from the full trajectory's save, but its tensors must agree.
    check(digest(gc.ng.TRAINING) == gc.ng.LOCK, "A6 training receipt")
    saved = read(gc.ng.TRAINING)["runs"][gc.ng.BASE[a]]["saved"][str(t)]
    check(meta["weights"] == saved["weights"] and (t == 96 or meta["checkpoint_sha256"] == saved["file"]),
          "A6 shared prefix or original snapshot")


def verify_source(index, k, study, meta):
    a,s,m,t = k
    label = meta["label"]
    if study == "A6":
        original_weights(a,t,meta)
        check(index["A6",label] == meta and index["A7",label] == dict(meta,mode="base",reused=1)
              and index["A8",label] == dict(meta,mode="historic",reused=1), "A6 reuse changed")
    elif study != "A12":
        check(index[study,label] == dict(meta,mode=m if s=="constant" else s,reused=0),
              "prior selection source changed")


@lru_cache(None)
def complete_chain(owner):
    final, = jobs([owner])
    _,saved,_,runs,_,_ = pretrain_summary.load(final)
    return saved,runs


def new_run(d, stage, k, locks, choice):
    """Delegate every numerical and per-item check to the A7 reader."""
    a,s,m,t = k
    c = read(d/"config.json")
    check(c["manifests"] == rp.expected(stage) and c["fit_stage"] == stage, "peak manifests")
    src = Path(c["source_dir"])
    hashes = read(src/"sha256.json")
    files = ("peak_probe","rate_probe","continuation","scale_probe","rate_training")
    if stage == "recheck":
        files += ("peak_choice",)
    for name in files:
        file = "lt/"+name+".py"
        check(digest(src/file) == hashes[file] == digest(Path(__file__).with_name(name+".py")),
              "changed replay source "+name)
    # Keep A7/A8 receipt checks independent of the A12 recipe. Bind a private
    # copy of the A7 reader so its nested calls to A7 verification retain the
    # original version, and the underlying A6 weight reader stays untouched.
    probe = SimpleNamespace(plan=lambda stage,a,m,t:pp.plan(stage,a,s,m,t),check_lock=pp.check_lock)
    weight = fr.weight

    def snapshot(path,owner,arch,step):
        if read(path.parent/"result.json")["complete"]:
            return weight(path,owner,arch,step)
        # The normal A6 reader requires a complete run. A preemption may put
        # a selected snapshot in an earlier segment of a completed trajectory.
        pp.parent_snapshot(c)
        saved,runs = complete_chain(owner)
        check(path.parent.name in runs and path == Path(c["init"]) and c["arch"] == arch
              and c["fit_owner"] == owner and step == t, "peak segment lineage")
        state = torch.load(path,map_location="cpu",weights_only=False)
        check(state["arch"] == arch and state["step"] == step and state["stream"] == pp.STREAM
              and rp.model_hash(SimpleNamespace(state_dict=lambda:state["weights"])) == saved[step],
              "segment checkpoint")
        return saved[step],digest(path)

    reader = SimpleNamespace(**dict(vars(fr), weight=snapshot))
    replay = FunctionType(rg.new_run.__code__, dict(vars(rg),rp=probe,fr=reader,VERSION=pp.VERSION))
    return replay(d,stage,a,m,t,locks,choice)


def collect(paths, prior, rows, locks, choice=None, frozen=None):
    check((choice is None) == (frozen is None), "mixed stages")
    stage = "recheck" if choice else "select"
    tag = fp.HOLD[stage]
    keys = [tuple(k) for k in frozen["required"]] if choice else candidates()
    index = {} if choice else source_index(paths,prior)
    tasks = {k:job(stage,k,prior) for k in keys}
    # A6 establishes the actual row, menu, feature and position comparators.
    ordered = sorted(keys,key=lambda k:tasks[k][0] != "A6")
    names = [tasks[k][1] for k in ordered]
    check(len(set(names)) == len(keys) and tasks[ordered[0]][0] == "A6", "evaluation labels")
    dirs = jobs(names)
    data,sources,training,parts = {},[],[],{}
    for k,d in zip(ordered,dirs,strict=True):
        a,s,m,t = k
        study,label = tasks[k]
        receipt = (choice if study == "A12" else paths[study]) if choice else None
        if study == "A6":
            arrays,meta = fr.parse(d,stage,*rg.old_key(a,t),locks,receipt)
        elif study == "A12":
            arrays,meta = new_run(d,stage,k,locks,receipt)
        else:
            arrays,meta = rg.new_run(d,stage,a,m if study == "A7" else s,t,locks,receipt)
        check(meta["label"] == label, "evaluation label drift")
        fr.stable(locks,k,(meta["parent"],meta["checkpoint_sha256"],meta["weights"]))
        if not choice:
            verify_source(index,k,study,meta)
            training.append(dict(schedule=s,**rg.anchor(arrays,a,m,t)))
        data[k] = arrays[tag]
        parts[k],audit = gc.decompose(d,tag,rows,data[k])
        sources.append(dict(meta,study=study,mode=m,schedule=s,reused=int(study!="A12"),**audit))
        print(label,d.name,"verified",flush=True)
    if choice:
        check({key(r):r["checkpoint_sha256"] for r in sources} ==
              {tuple(k):h for *k,h in frozen["selected_weights"]}, "changed recheck weights")
    return data,sources,training,parts


def estimates(y, arr, parts, w):
    values = gc.estimates(y,arr,parts,w)
    # The decomposition terms are contributions to the three-question mean.
    # Also provide each complete question CE on its own scale.
    for subset in ("all","visible","normal","invisible"):
        for field in fp.SINGLES:
            names = ["vis"] if field == "vis" else [field+"_binary",field+"_specific"]
            x = 3*sum(values[subset,f][0] for f in names)
            keep = slice(None) if subset == "all" else y == subset
            check(abs(x[0]-arr[field+"_ce"][keep].mean()) <= gc.fn.TOL, "question CE")
            values[subset,field+"_ce"] = x,None
    return values


def contrasts(cells):
    for policy,m,n in (("nine","nine","nine"), *(("same_peak",m,m) for m in MODES),
                       ("equal_sum","base","fast"), ("equal_sum","slow","base")):
        pairs = {}
        for a in NETS:
            before,after = cells[a,"constant",m],cells[a,"warm_cosine",n]
            pairs[a] = (before,after)
            yield policy,m,n,a,(before,),(after,)
        yield policy,m,n,"t320-m512",pairs["m512"],pairs["t320"]


def comparisons(stats,y,decisions):
    cells = endpoints(decisions)
    check(set(stats) == set(cells.values()), "unexpected comparison coverage")
    for policy,m,n,arch,before,after in contrasts(cells):
        for subset,metric in stats[before[0]]:
            count = len(y) if subset=="all" else int((y == subset).sum())

            def value(keys):
                values = [stats[k][subset,metric][0] for k in keys]
                return values[0] if len(keys) == 1 else values[1]-values[0]

            left,right = value(before),value(after)
            delta = right-left
            lo,hi,draws = gc.recall.interval(delta)
            up = down = None
            if len(before) == 1:
                x,z = [stats[k][subset,metric][1] for k in before+after]
                if x is not None:
                    up,down = int((z>x).sum()),int((z<x).sum())
                    check(len(x) == len(z) == count and abs(delta[0]-(up-down)/count) <= gc.fn.TOL,
                          "transition accounting")
            yield dict(policy=policy,constant=m,warm_cosine=n,arch=arch,subset=subset,metric=metric,
                       n=count,before=left[0],after=right[0],delta=delta[0],lo=lo,hi=hi,draws=draws,
                       up=up,down=down,checkpoints="/".join(f"{k[2]}-{k[3]}" for k in before+after))


def tables(d, stage, rows, data, parts, w, decisions):
    y = np.asarray([r["visibility"] for r in rows])
    metrics,stats,points = [],{},[]
    for k,arr in data.items():
        a,s,m,t = k
        head = dict(arch=a,schedule=s,mode=m,step=t,lr=rp.RATES[m])
        metrics.append(dict(head,**fc.line(rows,arr,fp.HOLD[stage],"all")))
        stats[k] = estimates(y,arr,parts[k],w)
        for (subset,metric),(values,bits) in stats[k].items():
            count = len(y) if subset=="all" else int((y == subset).sum())
            lo,hi,draws = gc.recall.interval(values)
            points.append(dict(head,subset=subset,metric=metric,n=count,mean=values[0],lo=lo,hi=hi,
                               draws=draws,count=int(bits.sum()) if bits is not None else None))
    effects = list(comparisons(stats,y,decisions)) if stage == "recheck" else []
    check(all(r["draws"] == len(w)-1 for r in points+effects), "incomplete product draws")
    fc.save(d,"metrics",metrics)
    fc.save(d,"points",points)
    if effects:
        fc.save(d,"comparisons",effects)


def costs(choice):
    for r in choice["decisions"]:
        a,s,m,t = key(r)
        n = sum(k[:2] == [a,s] for k in choice["required"])
        pending = sum(k[:2] == [a,s] for k in choice["pending"])
        yield dict(arch=a,schedule=s,mode=m,step=t,final_objects=t*8,final_answers=t*24,
                   final_nonzero_steps=t-int(s=="warm_cosine" and t==384),
                   search_trajectories=3,search_steps=3*384,search_answers=3*384*24,
                   select_candidates=9,select_questions=9*fp.SIZE*3,anchor_questions=9*192*3,
                   recheck_candidates=n,recheck_questions=n*fp.SIZE*3,new_recheck=pending)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a6",type=Path,required=True,help="A6 selection directory")
    ap.add_argument("--a7",type=Path,required=True,help="A7 rate_choices.json")
    ap.add_argument("--a8",type=Path,required=True,help="A8 schedule_choices.json")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--recheck",type=Path,help="A12 peak_choices.json")
    args = ap.parse_args()
    started = time.monotonic()
    d = args.out
    check(__debug__ and d.parent == ROOT/"scores" and d.resolve() == d and not d.exists(), "fresh output")
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU scoring only")
    pp.prereg()
    paths = dict(A6=args.a6/"choices.json", A7=args.a7, A8=args.a8)
    prior = previous(paths)
    stage = "recheck" if args.recheck else "select"
    if args.recheck:
        frozen = audit_receipt(args.recheck,paths)
    locks = {}
    rows,w = gc.cohort("select")
    data,sources,train,parts = collect(paths,prior,rows,locks)
    chosen = selection(paths,prior,data,sources,w[1:]/len(rows))
    if args.recheck:
        check(chosen == frozen, "selection replay mismatch")
        seen = {r["group_id"] for r in rows}
        rows,w = gc.cohort(stage)
        check(not seen.intersection(r["group_id"] for r in rows), "selection leakage")
        data,sources,_,parts = collect(paths,prior,rows,locks,args.recheck,frozen)
    d.mkdir()
    if not args.recheck:
        new(d/RECEIPT,chosen)
        for name in ("grid","decisions"):
            fc.save(d,name,chosen[name])
        fc.save(d,"training",train)
        fc.save(d,"cost",list(costs(chosen)))
    fc.save(d,"sources",sources)
    tables(d,stage,rows,data,parts,w,chosen["decisions"])
    new(d/"summary.json",dict(stage=stage,version=pp.VERSION,command=sys.orig_argv,modules=modules(),
        choice=digest(args.recheck) if args.recheck else None,prior=chosen["prior"],
        preregistration=pp.PLAN_SHA,training=pp.TRAIN_SHA,panel=fp.LOCK[fp.HOLD[stage]],
        seed=fc.SEED,draws=fc.DRAWS,tolerance=gc.fn.TOL,max_error=max(r["max_error"] for r in sources),
        numpy=np.__version__,python=sys.version,elapsed=time.monotonic()-started,
        outputs={f.name:digest(f) for f in sorted(d.iterdir())}))
    print(d,digest(d/"summary.json"))


if __name__ == "__main__":
    main()
