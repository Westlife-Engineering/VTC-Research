"""A12c. Select a peak at step 384, then replay the frozen objective contrasts."""
import argparse
import csv
from itertools import product
import os
from pathlib import Path
import sys
import time

import numpy as np

from . import peak_choice as pc, peak_screen as ps
from .locks import ROOT, digest
from .peak_probe import NETS, SCHEDULES, MODES, read
from .records import EXP, new
from .score_io import check

PLAN = "633c86a3bfacb5ceb9d6938839d69eaf541659ffa10b863c2f0e0344e7a6e755"
SUPPLEMENT = "1294767414cad8f6ab9176d8eac95d4818e97d9ff6ea7ae0b18d823a0700ee88"
KEYS = tuple(product(NETS, SCHEDULES, MODES, (384,)))
# Each tuple is (population, metric). Only literal first-token hits enter singles.
RULES = dict(ce=("all","ce"), visible=("visible","singles"), all=("all","singles"),
             conditional=("visible","conditional_per_question"))
METRICS = (*RULES.values(), ("visible","joint_strict"), ("visible","vis_alarm"),
           ("normal","vis_alarm"), ("invisible","vis_alarm"))
FROZEN_FILES = {"choices.json","choices.csv","grid.csv","sources.csv"}


def prereg():
    d = ROOT/"scores/a12c-prereg"
    plan, supplement = d/"PEAK-OBJECTIVE.md", d/"PRODUCT-CHECK.md"
    check(plan.resolve() == plan and supplement.resolve() == supplement and digest(plan) == PLAN
          and digest(supplement) == SUPPLEMENT and (EXP/"records"/plan.name).read_bytes().startswith(
              plan.read_bytes()+supplement.read_bytes()), "A12c preregistration")
    check(MODES == ("base","slow","fast") and pc.fc.SEED == 20261228 and pc.fc.DRAWS == 2000
          and len(KEYS) == 12, "objective protocol")


def verify(d, sha, stage, files):
    # Reject a wrong stage before accessing any of its tables.
    path = d/"summary.json"
    check(path.resolve() == path and d.parent == ROOT/"scores" and digest(path) == sha,
          "summary location or digest")
    info = read(path)
    check(info["stage"] == stage and set(info["outputs"]) == files and
          all((d/f).resolve() == d/f for f in files), "wrong stage or files")
    return ps.verify(d,sha)


def objects(y):
    """Stratified object multiplicities, preserving every paired answer and arm."""
    rng = np.random.default_rng(pc.fc.SEED)
    w = np.zeros((pc.fc.DRAWS+1,len(y)),dtype=int)
    w[0] = 1
    for state in ("visible","normal","invisible"):
        keep = y == state
        n = int(keep.sum())
        check(n > 0, "empty object stratum")
        w[1:,keep] = rng.multinomial(n,np.full(n,1/n),size=pc.fc.DRAWS)
    check(np.all(w.sum(1) == len(y)), "object coverage")
    return w


def observations(y, data, parts):
    """Use the same per-object CE decomposition as A12 points.csv."""
    check(set(data) == set(parts) == set(KEYS), "incomplete terminal grid")
    out = {}
    for k in KEYS:
        x, terms = data[k], parts[k]
        check(terms.shape == (len(y),len(pc.gc.fn.FIELDS)) and
              np.allclose(x["ce"],terms[:,-1],atol=pc.gc.fn.TOL,rtol=0), "CE identity")
        # Specific loss in fit_null is the sum of two conditional losses divided by three.
        conditional = terms[:,pc.gc.fn.FIELDS.index("specific")] * 1.5
        check(not np.any(conditional[y!="visible"]), "conditional loss off visible")
        out[k] = {}
        for subset,metric in METRICS:
            keep = y == subset if subset != "all" else np.ones(len(y),bool)
            v = conditional if metric == "conditional_per_question" else x[metric]
            check(keep.any() and v.shape == y.shape and np.isfinite(v).all()
                  and np.all(v >= 0), "invalid observations")
            if metric in ("singles","vis_alarm","joint_strict"):
                check(np.isin(v,(0,1)).all(), "nonbinary answer")
            out[k][subset,metric] = v[keep].astype(float)
    return out


def block(y, subset, w):
    weights = w if subset == "all" else w[:,y == subset]
    check(len(w) == pc.fc.DRAWS+1 and w.shape[1] == len(y) and np.all(weights[0] == 1)
          and np.all(weights >= 0) and np.all(weights.sum(1) > 0), "unpaired draws")
    return weights


def choose(obs, y, w, refs):
    check(set(obs) == set(refs) == set(KEYS), "missing terminal candidates")
    grid, decisions = [], []
    for a,s in product(NETS,SCHEDULES):
        keys = [(a,s,m,384) for m in MODES]
        picks = {}
        for rule,field in RULES.items():
            weights = block(y,field[0],w)
            x = np.stack([obs[k][field] for k in keys])
            # Sum integer multiplicities before dividing so tied counts stay tied.
            scores = (weights @ x.T) / weights.sum(1,keepdims=True)
            scores[0] = x.mean(1)
            maximize = field[1] == "singles"
            idx = picks[rule] = scores.argmax(1) if maximize else scores.argmin(1)
            i = int(idx[0])
            ties = [m for j,m in enumerate(MODES) if scores[0,j] == scores[0,i]]
            freq = np.bincount(idx[1:],minlength=3)/pc.fc.DRAWS
            for j,m in enumerate(MODES):
                grid.append(dict(arch=a,schedule=s,rule=rule,mode=m,step=384,lr=pc.rp.RATES[m],
                    n=x.shape[1],direction="max" if maximize else "min",score=float(scores[0,j]),
                    frequency=float(freq[j]),selected=int(i==j),checkpoint_sha256=refs[keys[j]]))
            decisions.append(dict(grid[-3+i],ties="/".join(ties),ce_mode=MODES[picks["ce"][0]],
                match=int(i==picks["ce"][0]),match_frequency=float(np.mean(idx[1:]==picks["ce"][1:])),
                **{"p_"+m:float(freq[j]) for j,m in enumerate(MODES)}))
    return grid, decisions


def effects(decisions, obs, y, product_w):
    cells = {(r["arch"],r["schedule"],r["rule"]):pc.key(r) for r in decisions}
    check(len(cells) == len(decisions) and set(cells) == set(product(NETS,SCHEDULES,RULES))
          and set(cells.values()) <= set(KEYS), "objective decision keys")
    object_w = objects(y)
    for subset,metric in METRICS:
        paired = [block(y,subset,w) for w in (object_w,product_w)]
        for a,s in product(NETS,SCHEDULES):
            before = cells[a,s,"ce"]
            for rule in ("visible","all","conditional"):
                after = cells[a,s,rule]
                x,z = (obs[k][subset,metric] for k in (before,after))
                diff = z-x
                intervals = [pc.gc.recall.interval((w @ diff)/w.sum(1)) for w in paired]
                (lo,hi,n),(pl,ph,pn) = intervals
                check(n == pn == pc.fc.DRAWS and (before != after or
                      (lo == hi == pl == ph == 0 and not np.any(diff))), "draw coverage")
                up = down = None
                if metric in ("singles","vis_alarm","joint_strict"):
                    up,down = int((diff>0).sum()),int((diff<0).sum())
                    check(up-down == diff.sum(), "paired transitions")
                yield dict(arch=a,schedule=s,rule=rule,ce_mode=before[2],mode=after[2],step=384,
                           subset=subset,metric=metric,n=len(x),before=x.mean(),after=z.mean(),
                           delta=diff.mean(),lo=lo,hi=hi,product_lo=pl,product_hi=ph,draws=n,
                           up=up,down=down)


def collect(stage, rows, peak, frozen, locks):
    """Replay only the twelve terminal jobs with A12's original per-item readers."""
    paths = {s:Path(v["path"]) for s,v in frozen["prior"].items()}
    prior = pc.previous(paths)
    check(pc.locks_for(paths) == frozen["prior"], "prior source drift")
    index = pc.source_index(paths,prior) if stage == "select" else None
    jobs = {k:pc.job(stage,k,prior) for k in KEYS}
    ordered = sorted(KEYS,key=lambda k:jobs[k][0] != "A6")
    labels = [jobs[k][1] for k in ordered]
    check(len(set(labels)) == len(KEYS) and jobs[ordered[0]][0]=="A6", "endpoint labels")
    data, parts, sources = {}, {}, []
    for k,d in zip(ordered,pc.jobs(labels),strict=True):
        a,s,m,t = k
        study,label = jobs[k]
        receipt = paths.get(study,peak) if stage == "recheck" else None
        if study == "A6":
            arrays,meta = pc.fr.parse(d,stage,*pc.rg.old_key(a,t),locks,receipt)
        elif study == "A12":
            arrays,meta = pc.new_run(d,stage,k,locks,receipt)
        else:
            arrays,meta = pc.rg.new_run(d,stage,a,m if s=="constant" else s,t,locks,receipt)
        check(meta["label"] == label and meta["stage"] == stage, "wrong endpoint")
        pc.fr.stable(locks,k,(meta["parent"],meta["checkpoint_sha256"],meta["weights"]))
        if stage == "select":
            pc.verify_source(index,k,study,meta)
        tag = pc.fp.HOLD[stage]
        data[k] = arrays[tag]
        parts[k],audit = pc.gc.decompose(d,tag,rows,data[k])
        sources.append(dict(meta,study=study,mode=m,schedule=s,reused=int(study!="A12"),**audit))
        print(label,d.name,"verified",flush=True)
    refs = {tuple(k):h for *k,h in frozen["selected_weights"] if k[-1] == 384}
    check({pc.key(r):r["checkpoint_sha256"] for r in sources} == refs, "terminal weights")
    return data,parts,sources,refs


def verify_csv(path, expected, terminal=False):
    with path.open() as f:
        rows = [r for r in csv.DictReader(f) if not terminal or int(r["step"]) == 384]
    def ordered(items):
        return sorted(items,key=pc.key) if terminal else items
    check(ordered(rows) == ordered([{k:str(v) if v is not None else "" for k,v in r.items()}
                                    for r in expected]), "changed table "+path.name)


def replay(d, stage, peak, frozen, locks, seen=()):
    rows,w = pc.gc.cohort(stage)
    ids = {r["group_id"] for r in rows}
    check(len(ids) == len(rows) and ids.isdisjoint(seen), "overlap or duplicate object")
    y = np.array([r["visibility"] for r in rows])
    data,parts,sources,refs = collect(stage,rows,peak,frozen,locks)
    verify_csv(d/"sources.csv",sources,terminal=True)
    obs = observations(y,data,parts)
    with (d/"points.csv").open() as f:
        points = set()
        for r in csv.DictReader(f):
            field = r["subset"],r["metric"]
            if int(r["step"]) != 384 or field not in METRICS:
                continue
            k = r["arch"],r["schedule"],r["mode"],384
            values = obs[k][field]
            check((k,field) not in points and int(r["n"]) == len(values)
                  and abs(float(r["mean"])-values.mean()) <= pc.gc.fn.TOL, "A12 point mismatch")
            points.add((k,field))
    check(points == set(product(KEYS,METRICS)), "missing A12 points")
    return ids,y,w,obs,sources,refs


def modules():
    return dict(pc.modules(),peak_screen=digest(Path(ps.__file__)),peak_objective=digest(Path(__file__)))


def select(d, sha):
    verify(d,sha,"select",pc.TABLES | {pc.RECEIPT,"points.csv","cost.csv"})
    peak = d/pc.RECEIPT
    frozen = pc.audit_receipt(peak)
    locks = {}
    ids,y,w,obs,sources,refs = replay(d,"select",peak,frozen,locks)
    grid,decisions = choose(obs,y,w,refs)
    check({pc.key(r):r["score"] for r in grid if r["rule"]=="ce"} ==
          {pc.key(r):r["ce"] for r in frozen["grid"] if r["step"]==384}, "A12 terminal CE drift")
    outcome = dict(plan=PLAN,supplement=SUPPLEMENT,modules=modules(),source=sha,
                   peak=digest(peak),seed=pc.fc.SEED,draws=pc.fc.DRAWS,
                   panel=pc.fp.LOCK["a6_select"],provenance=pc.fr.sha(sources),
                   grid=grid,decisions=decisions)
    return outcome,sources,(ids,peak,frozen,locks)


def recheck(args, outcome, selection_sources, context):
    # Recompute every original decision and validate its receipt before even
    # opening the downstream summary or asking for the recheck cohort.
    info = verify(args.frozen,args.frozen_sha,"select",FROZEN_FILES)
    keys = ("source","modules","plan","supplement","panel","seed","draws","peak")
    check(all(info[k] == outcome[k] for k in keys) and info["source"] == args.select_sha
          and info["frozen"] is None and info["recheck"] is None
          and read(args.frozen/"choices.json") == outcome, "changed objective choices")
    for name,rows in (("sources",selection_sources),("grid",outcome["grid"]),
                      ("choices",outcome["decisions"])):
        verify_csv(args.frozen/(name+".csv"),rows)
    ids,peak,frozen,locks = context
    info = verify(args.recheck,args.recheck_sha,"recheck",
                  {"sources.csv","points.csv","metrics.csv","comparisons.csv"})
    check(info["version"] == pc.pp.VERSION and info["modules"] == pc.modules()
          and info["choice"] == outcome["peak"] == digest(peak) and info["prior"] == frozen["prior"]
          and info["panel"] == pc.fp.LOCK["a6_recheck"] and info["training"] == pc.pp.TRAIN_SHA
          and info["preregistration"] == pc.pp.PLAN_SHA and info["seed"] == pc.fc.SEED
          and info["draws"] == pc.fc.DRAWS, "wrong A12 recheck")
    _,y,w,obs,sources,_ = replay(args.recheck,"recheck",peak,frozen,locks,ids)
    return sources,list(effects(outcome["decisions"],obs,y,w))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("select","frozen","recheck"):
        parser.add_argument("--"+name,type=Path,required=name=="select")
        parser.add_argument("--"+name+"-sha",required=name=="select")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    flags = [args.frozen,args.frozen_sha,args.recheck,args.recheck_sha]
    check(all(flags) or all(x is None for x in flags), "incomplete second stage")
    d = args.out
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES")=="" and d.resolve()==d and
          d.parent==ROOT/"scores" and d.name.startswith("a12c-") and not d.exists(),
          "fresh CPU output required")
    started = time.monotonic()
    prereg()
    outcome,sources,context = select(args.select,args.select_sha)
    if args.recheck:
        sources,comparisons = recheck(args,outcome,sources,context)
        d.mkdir()
        pc.fc.save(d,"effects",comparisons)
    else:
        d.mkdir()
        new(d/"choices.json",outcome)
        pc.fc.save(d,"choices",outcome["decisions"])
        pc.fc.save(d,"grid",outcome["grid"])
    pc.fc.save(d,"sources",sources)
    stage = "recheck" if args.recheck else "select"
    new(d/"summary.json",dict(stage=stage,source=args.select_sha,peak=outcome["peak"],
        frozen=args.frozen_sha,recheck=args.recheck_sha,plan=PLAN,supplement=SUPPLEMENT,
        command=sys.orig_argv,modules=outcome["modules"],seed=pc.fc.SEED,draws=pc.fc.DRAWS,
        panel=pc.fp.LOCK[pc.fp.HOLD[stage]],elapsed=time.monotonic()-started,
        numpy=np.__version__,python=sys.version,outputs={p.name:digest(p) for p in sorted(d.iterdir())}))
    print(d,digest(d/"summary.json"))


if __name__ == "__main__":
    main()
