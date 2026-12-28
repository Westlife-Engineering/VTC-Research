"""A7. Compare the fixed-rate and equal-grid policies on untouched queries."""
import argparse
import ast
import gzip
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

from . import fit_choice as fc, fit_probe as fp, fit_read as fr, rate_probe as rp
from .locks import ROOT, digest
from .rate_probe import VERSION, STEPS, PLAN_SHA, ARCHES, RATES
from .records import labels, read, new
from .score_io import check, unique_keys

# Lexicographic tie order fixed by the study, not by directory order.
ALL = tuple((m,t) for t in STEPS for m in ("base","slow","fast"))
BASE = tuple(x for x in ALL if x[0]=="base")
ANCHORS = (("base",0), ("base",96), ("base",384))
POLICIES = {"three":BASE, "nine":ALL}


def old_key(a,t):
    return fc.key(a,"original",t)


def frozen(path,stage):
    s = read(path/"summary.json")
    check(s["stage"]==stage and s["version"]==fp.VERSION and
          all(digest(path/f)==h for f,h in s["outputs"].items()), "A6 tables changed")
    return s


def load_a6(path):
    selection = frozen(path,"select")
    c = read(path/"choices.json")
    check(c["select"]==fp.LOCK["a6_select"] and c["recheck"]==fp.LOCK["a6_recheck"]
          and selection["outputs"]["choices.json"]==digest(path/"choices.json"), "A6 choices")
    return c


def new_run(d,stage,arch,mode,step,locks,choice):
    c,_ = fr.receipt(d,"eval")
    recipe = rp.plan(stage,arch,mode,step)
    check(all(c[k]==v for k,v in recipe.items()) and c.get("fit_choice")==
          (str(choice) if choice is not None else None),"job or choice")
    for field in ("env_hash","dataset_revision","model_revision","precision","attention"):
        fr.stable(locks,field,c[field])
    src = Path(c["source_dir"])
    hashes = read(src/"sha256.json")
    for module in ("lt/fit_probe.py","lt/learn.py","lt/host.py","lt/routes.py","lt/rate_probe.py"):
        h = digest(src/module)
        check(h==hashes[module],"source changed")
        fr.stable(locks,module,h)
    worker = src/"lt/worker.py"
    check(digest(worker)==hashes["lt/worker.py"],"worker changed")
    node = next(n for n in ast.parse(worker.read_text()).body if getattr(n,"name",None)=="task_ce")
    fr.stable(locks,"task_ce",ast.dump(node))
    for file in ("fit_probe","rate_probe"):
        fn = next(n for n in ast.parse((src/"lt"/(file+".py")).read_text()).body
                  if getattr(n,"name",None)=="evaluate")
        fr.stable(locks,"evaluate",ast.dump(fn))
    init = Path(c["init"])
    w,h = fr.weight(init,c["fit_owner"],arch,step)
    result = read(d/"result.json")
    tag = fp.HOLD[stage]
    rows = []
    for file,source in c["manifests"].items():
        subset,hp = fr.manifest(Path(file).stem)
        check(hp==source, "input hash")
        rows.extend(subset)
    tags = rp.check_lock(c,rows)
    n = len(rows)
    check(result["weights"]==w and c["init_sha256"]==h and
          result["checkpoint"]==step and result["fit_probe"]==VERSION and
          result["items"]==result["processed"]==n and result["cache_hits"]==2*n and
          result["predictions"]==3*n and not result["cache_writes"] and
          set(result["counts"])==set(c["panels"]), "incomplete or incorrect checkpoint")
    obs = {panel:[] for panel in c["panels"]}
    with gzip.open(d/"layouts.jsonl.gz","rt") as layouts,(d/"pred.jsonl").open() as answers:
        for j,(row,(panel,i)) in enumerate(zip(rows,tags,strict=True)):
            layout = json.loads(next(layouts),object_pairs_hook=unique_keys)
            triple = [json.loads(next(answers),object_pairs_hook=unique_keys) for _ in range(3)]
            obs[panel].append(fr.triplet(d,c,row,panel,i,j,layout,triple))
            key = fr.sha([row["view_id"],layout["route"],row["support_view_ids"][:1],
                          [p["question_id"] for p in triple],[p["length"] for p in triple],layout["slots"]])
            check(row["view_id"] in locks, "missing A6 input comparator")
            fr.stable(locks,row["view_id"],(key,tuple(layout["positions"])))
        check(not answers.readline() and not layouts.readline(), "trailing predictions")
    arrays = {}
    for panel,items in obs.items():
        data = {k:np.array([item[k] for item in items],float) for k in items[0]}
        check(len(items)==result["counts"][panel]==len(fr.manifest(panel)[0]) and
              math.isclose(float(data["ce"].mean()),result["panel_ce"][panel],abs_tol=2e-6), "CE mismatch")
        arrays[panel] = data
    return arrays,dict(label=c["label"],run=d.name,parent=init.parent.name,checkpoint_sha256=h,
                     weights=w,config=digest(d/"config.json"),evidence=digest(d/"evidence.json"),
                     source_hash=c["source_hash"],stage=stage,arch=arch,phase=mode,step=step)


def anchor(arrays,arch,mode,step):
    panel = next(p for p in arrays if p not in fp.HOLD.values())
    rows,_ = fr.manifest(panel)
    fixed,h = fr.manifest(rp.ANCHOR)
    check(h==rp.ANCHOR_SHA and rows[:192]==fixed, "training panel changed")
    return dict(arch=arch,mode=mode,step=step,**fc.line(rows,arrays[panel],"fixed192","all",192))


def reusable(a,m,t,stage,a6):
    return m=="base" and (stage=="select" or list(old_key(a,t)) in a6["needed"])


def collect(a6dir,stage,keys,choice=None):
    a6 = load_a6(a6dir)
    def name(a,m,t):
        if reusable(a,m,t,stage,a6):
            return fp.plan(stage,*old_key(a,t))["label"]
        return rp.plan(stage,a,m,t)["label"]
    ordered = sorted(set(keys),key=lambda k:(not reusable(*k,stage,a6),k))
    dirs = labels(*(name(*k) for k in ordered))
    locks,data,sources,train = {},{},[],[]
    for (a,m,t),d in zip(ordered,dirs,strict=True):
        reused = reusable(a,m,t,stage,a6)
        if reused:
            receipt = a6dir/"choices.json" if stage=="recheck" else None
            arrays,meta = fr.parse(d,stage,*old_key(a,t),locks,receipt)
        else:
            arrays,meta = new_run(d,stage,a,m,t,locks,choice)
        data[a,m,t] = arrays[fp.HOLD[stage]]
        if stage=='select':
            train.append(anchor(arrays,a,m,t))
        sources.append(dict(meta,mode=m,reused=int(reused)))
        print(meta["label"],d.name,"verified",flush=True)
    check(len(data)==len(keys), "ambiguous candidate")
    return data,sources,train


def choose(data,weights):
    points,decisions,required = [],[],set()
    for a in ARCHES:
        required.update((a,m,t) for m,t in ANCHORS)
        for policy,keys in POLICIES.items():
            losses = np.stack([data[a,m,t]["ce"] for m,t in keys])
            i,_,frequency,_,gaps = fc.select(losses,weights)
            mode,step = keys[i]
            required.add((a,mode,step))
            decisions.append(dict(arch=a,policy=policy,mode=mode,step=step,lr=RATES[mode],
                                  selection_ce=float(losses[i].mean()),frequency=float(frequency[i])))
            for j,(m,t) in enumerate(keys):
                lo,hi = fc.ci(gaps[:,j])
                points.append(dict(arch=a,policy=policy,mode=m,step=t,lr=RATES[m],selected=int(i==j),
                                   ce=float(losses[j].mean()),frequency=float(frequency[j]),
                                   gap=float((losses[j]-losses[i]).mean()),lo=lo,hi=hi))
    return points,decisions,sorted(required)


def paired(data,rows,decisions,weights):
    out = []
    decision = {(v["arch"],v["policy"]):(v["mode"],v["step"]) for v in decisions}
    state = np.asarray([r["visibility"] for r in rows])
    choices = {**decision,**{(a,str(t)):("base",t) for a in ARCHES for _,t in ANCHORS}}
    for field,subset in (("ce","all"),("hit","all"),("brier","all"),("vis_ce","all"),
                         ("type_ce","all"),("loc_ce","all"),("singles","visible"),
                         ("joint_strict","visible"),("vis_alarm","normal"),("vis_alarm","invisible"),
                         ("vis_alarm","visible"),("loc_hit","visible"),("type_hit","visible")):
        keep = state==subset if subset!="all" else np.ones(len(rows),bool)
        w = weights[:,keep]
        w = w[w.sum(axis=1)>0]
        w = w/w.sum(axis=1,keepdims=True)
        binary = field in ("singles","joint_strict","vis_alarm","loc_hit","type_hit")
        def vector(a,policy):
            return data[(a,*choices[a,policy])][field][keep]

        def contrast(a,b,method,left,right,u,v,pair=True):
            x = right-left
            lo,hi = fc.ci(w@x)
            out.append(dict(arch=a,reference=b,contrast=method,metric=field,subset=subset,
                        policy_left=u,policy_right=v,n=len(x),before=float(left.mean()),after=float(right.mean()),
                        delta=float(x.mean()),lo=lo,hi=hi,draws=len(w),
                        up=int((x>0).sum()) if pair and binary else None,
                        down=int((x<0).sum()) if pair and binary else None))
        for a in ARCHES:
            for u,v in (("three","nine"), ("0","nine"), ("96","nine"), ("384","nine")):
                contrast(a,a,v+"_vs_"+u,vector(a,u),vector(a,v),u,v)
            if a!="m512":
                gap = {}
                for v in ("96","384","three","nine"):
                    l,r = vector("m512",v),vector(a,v)
                    contrast(a,"m512","architecture_"+v,l,r,v,v)
                    gap[v] = r-l
                contrast(a,"m512","rate_interaction",gap["three"],gap["nine"],"three","nine",False)
    return out


def verify_choices(path,a6dir):
    c = read(path)
    report = read(path.parent/"summary.json")
    check(path.name=="rate_choices.json" and report["version"]==c["version"]==VERSION and
          c["preregistration"]==PLAN_SHA and report["stage"]=="select" and
          all(digest(path.parent/f)==h for f,h in report["outputs"].items()) and
          c["a6_choices"]==digest(a6dir/"choices.json") and c["panels"]==fp.LOCK, "rate receipt")
    keys = {(a,m,t) for a in ARCHES for m,t in ANCHORS}
    for item in c["decisions"]:
        check((item["mode"],item["step"]) in POLICIES[item["policy"]],"policy membership")
        keys.add((item["arch"],item["mode"],item["step"]))
    check({(x["arch"],x["policy"]) for x in c["decisions"]}==
          {(a,p) for a in ARCHES for p in POLICIES} and len(c["decisions"])==8
          and sorted(keys)==[tuple(x) for x in c["required"]], "choice coverage")
    return c


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a6",type=Path,required=True,help="A6 frozen selection directory")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--recheck",type=Path,help="A7 rate_choices.json")
    a = p.parse_args()
    d = a.out
    start = time.monotonic()
    check(d.parent==ROOT/"scores" and not d.exists(),"output")
    a6 = load_a6(a.a6)
    stage = "recheck" if a.recheck else "select"
    if a.recheck:
        c = verify_choices(a.recheck,a.a6)
        keys = [tuple(x) for x in c["required"]]
    else:
        keys = [(arch,m,t) for arch in ARCHES for m,t in ALL]
    data,sources,train = collect(a.a6,stage,keys,a.recheck)
    tag = fp.HOLD[stage]
    rows,h = fr.manifest(tag)
    check(h==fp.LOCK[tag],"wrong panel")
    weights = fc.product_matrix([r["category"] for r in rows])
    curves = [dict(arch=arch,mode=m,lr=RATES[m],step=t,**fc.line(rows,arr,tag,"all"))
              for (arch,m,t),arr in data.items()]
    d.mkdir()
    refs = {(s["arch"],s["mode"],s["step"]):s["checkpoint_sha256"] for s in sources}
    if stage=="select":
        points,decisions,needed = choose(data,weights)
        neweval = {rp.plan("recheck",*k)["label"]:refs[k] for k in needed
                   if not reusable(*k,"recheck",a6)}
        new(d/"rate_choices.json",dict(version=VERSION,panels=fp.LOCK,decisions=decisions,
              a6_choices=digest(a.a6/"choices.json"),required=needed,evaluations=neweval,
              selected_weights=[[a,m,t,refs[a,m,t]] for a,m,t in needed if t],
              preregistration=PLAN_SHA,training_grid=rp.TRAIN_SHA,provenance=fr.sha(sources)))
        fc.save(d,"decisions",decisions)
        fc.save(d,"grid",points)
        fc.save(d,"training",train)
    else:
        check({(a,m,t):h for a,m,t,h in c["selected_weights"]}==
              {k:h for k,h in refs.items() if k[2]}, "selection vs recheck weights")
        fc.save(d,"comparisons",paired(data,rows,c["decisions"],weights))
    fc.save(d,"metrics",curves)
    fc.save(d,"sources",sources)
    new(d/"summary.json",dict(outputs={f.name:digest(f) for f in d.iterdir()},stage=stage,
         version=VERSION,command=sys.argv,a6=digest(a.a6/"choices.json"),seed=fc.SEED,draws=fc.DRAWS,
         choice=digest(a.recheck) if a.recheck else None,numpy=np.__version__,python=sys.version,
         elapsed=time.monotonic()-start,modules={m:digest(Path(__file__).with_name(m+".py"))
           for m in ("fit_probe","fit_read","fit_choice","rate_probe","rate_grid")}))
    print(d,digest(d/"summary.json"))


if __name__=="__main__":
    main()
