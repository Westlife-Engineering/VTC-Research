"""A13g. Compare specialist step 192 to 96 on both fixed K16 deployments."""
import argparse
from collections import defaultdict
import csv
import os
from pathlib import Path
import sys
import time

import numpy as np

from . import fit_null, specialist_routes as sr
from .control_score import read
from .dispatch import EXP, new
from .locks import ROOT, digest, disk
from .score_io import check

PRIOR = ROOT/"scores/a13-routes-20261228T122441Z-ae34a7cb-5e53-4fa1-b3c3-347af8a3e647"
RECEIPT = "d2fb76e41d175afa254f527e54320a5ce4101d21de3d7ec0e702bd0bc2a700f9"
PLAN = "a5ba87c2bf76c7140b4fe95b2b45fb66ae38ee5623382bc0e375fb58ef0e57f9"
SPEC = "a13-midpoint"
FIXED = "a13-dev-fixed"
GRID = tuple((a,t,m) for a in sr.NETS for t in sr.ROUTES for m in sr.st.RATES)
EXTRA = ("type_conditional_ce","loc_conditional_ce")


def config(parents, fixed):
    jobs = []
    for a,t,m in sorted(GRID):
        early,late = [parents[a,t,m,k] for k in (96,192)]
        check(early["owner"] == late["owner"] == f"A13-{a}-{t}-{m}" and
              early["run"] == late["run"] and early["weights"] != late["weights"], "training trajectory")
        jobs.append(dict(label=f"A13g-dev-{a}-{t}-{m}-96",adapter=f"a13g_{a}_{t}_{m}_96",arch=a,
                         init=early["init"],init_sha256=early["sha256"],specialist_plan=sr.st.PLAN_SHA,
                         midpoint_plan=PLAN))
    return dict(batch="A13g.dev.96",reserve_gib=32,common=fixed["common"],jobs=jobs)


def prepare():
    check(digest(PRIOR/"summary.json")==RECEIPT and
          digest(EXP/"records/SPECIALIST-MIDPOINT-EVAL.md")==PLAN, "A13g parent or protocol")
    old = read(PRIOR/"summary.json")
    check(old["training_receipt"]==digest(sr.st.TRAIN_DIR/"summary.json")
          and old["preregistration"]==sr.st.PLAN_SHA and old["groups"]==384
          and old["bootstrap"]==sr.fc.DRAWS and old["seed"]==sr.fc.SEED
          and all(digest(Path(__file__).with_name(k+".py"))==v for k,v in old["source"].items()),
          "training, source or protocol drift")
    _,_,specs,_ = sr.prepare(None)
    fixed = specs[FIXED]
    path = EXP/"configs"/(FIXED+".json")
    check(old["configuration"]=={FIXED:digest(path)} and read(path)==fixed, "changed final deployment")
    parents = sr.st.accepted()
    sources = {(*g,k):parents[(*g,k)] for g in GRID for k in (96,192)}
    check(len({p["weights"] for p in sources.values()})==16, "nonunique specialists")
    for (*_,step),src in sources.items():
        d = ROOT/"runs"/src["run"]
        p = d/f"step-{step:05d}.pt"
        check(p.resolve()==p and str(p)==src["init"] and digest(d/"config.json")==src["config"]
              and digest(d/"evidence.json")==src["evidence"]
              and digest(p)==src["sha256"]==read(d/"evidence.json")[p.name]["sha256"]
              and (step==96 or src in old["training"]), "unverified checkpoint "+str(p))
    return old,sources,{192:fixed,96:config(sources,fixed)}


def observe(row,pred):
    x = sr.observe(row,pred)
    if row["visibility"]=="visible":
        for field in ("type","loc"):
            p = pred[row["questions"][field]["question_id"]]
            gate,ce = fit_null.factor(p["option_order"],p["logits"],p["target"],True)
            check(abs(gate+ce-x[field+"_ce"])<fit_null.TOL, "conditional CE identity")
            x[field+"_conditional_ce"] = ce
    return x


def collect(old,sources,specs,steps):
    files,runs,obs,endpoints,configs = [],[],{},[],{}
    panels,rows,_ = sr.rd.fd.development(files)
    check(files==old["files"][:2] and len(rows)==384, "development inputs")
    train = sr.st.sl.training(sr.st.PANEL)
    for k,ref in (("group_id","support_group_ids"),("view_id","support_view_ids"),
                  ("image_sha256","support_sha256s")):
        ids = {v for r in rows for v in (r[k],r[ref][0])}
        check(ids.isdisjoint(v for r in train for v in (r[k],r[ref][0])), "train/dev overlap "+k)
    cached = sr.st.cache(rows)
    tok = sr.fit_read.tokenizer()
    final = {r["label"]:r for r in old["runs"] if r["step"]==192}
    check(len(final)==8, "final coverage")
    for step in steps:
        spec = specs[step]
        file = FIXED if step==192 else SPEC
        jobs = {j["label"]:dict(spec["common"],**j) for j in spec["jobs"]}
        if step==192:
            ids = {name:final[name]["run_id"] for name in jobs}
        else:
            ids = sr.rd.fd.registrations(jobs)
        for g in GRID:
            key = (*g,step)
            parent = sources[key]
            # deployment uses the original label only as its local lookup key.
            # Its exact config and snapshot checks still require the real A13g label.
            alias = sr.label(key)
            name = alias if step==192 else alias.replace("A13-dev-","A13g-dev-")
            plan = {alias:(ids[name],file,jobs[name])}
            job = sr.deployment(key,parent,old,plan,configs)
            trace = defaultdict(dict)
            raw,run = sr.vs.ingest(job,ROOT,panels,files,tok,trace,None)
            layout = {k:sr.nr.trace_hash(trace[k]) for k in ("query","position","support")}
            check(layout==old["trace"] and run["label"]==name and run["batches"]==[4]
                  and run["protocol"]["weights"]==parent["weights"] and set(raw)==set(sr.ROUTES),
                  "deployment, layout or weights")
            a,t,m = g
            record = dict(**run,arch=a,train=t,mode=m,step=step,parent=parent["run"])
            if step==192:
                check(record==final[name], "final run changed")
            else:
                base = final[sr.label((*g,192))]["protocol"]
                check(run["protocol"]==dict(base,weights=parent["weights"],init_sha256=parent["sha256"]),
                      "deployment protocol changed")
            runs.append(record)
            endpoints.append(dict(arch=a,train=t,mode=m,step=step,label=name,run=ids[name],parent=parent["run"],
                                  checkpoint_sha256=parent["sha256"],weights=parent["weights"]))
            for route,pred in raw.items():
                obs[(*key,route)] = [observe(row,pred) for row in rows]
            print(name,ids[name],"verified",flush=True)
    check(len({r["run_id"] for r in runs})==8*len(steps), "duplicate development run")
    meta = dict(parent=str(PRIOR),parent_sha256=RECEIPT,training_receipt=old["training_receipt"],
                training=list(sources.values()),configuration=configs,preregistration=PLAN,files=files,
                runs=runs,trace=old["trace"],definitions=old["definitions"],tokenizer=old["tokenizer"],
                cache_files=cached,groups=len(rows),panel=dict(groups=len(rows)))
    return panels,obs,endpoints,meta


def analyze(panels,obs,steps=(192,96),draws=sr.fc.DRAWS,seed=sr.fc.SEED):
    rows = panels["dev1"]+panels["dev2"]
    expected = {(*g,k,r) for g in GRID for k in steps for r in sr.ROUTES}
    check(steps in ((192,),(192,96)) and set(obs)==expected and all(len(x)==len(rows) for x in obs.values())
          and len({r["group_id"] for r in rows})==len(rows), "deployment coverage or repeated item")
    status = np.array([r["visibility"] for r in rows])
    products = np.array([r["category"] for r in rows])
    ix,cut = np.arange(len(rows)),len(panels["dev1"])
    counts,effects = [],[]
    for part,ids in (("pooled",ix),("dev1",ix[:cut]),("dev2",ix[cut:])):
        measures = list(sr.measures(status,ids))
        measures.extend((f,"visible",ids[status[ids]=="visible"]) for f in EXTRA)
        for metric,subset,ii in measures:
            field = "vis_score" if metric=="auc" else metric
            binary = metric not in ("auc","ce") and not metric.endswith("_ce")
            x = np.array([[v[i][field] for v in obs.values()] for i in ii],float)
            check(np.isfinite(x).all() and (not binary or np.isin(x,[0,1]).all()), "invalid metric")
            if metric=="auc":
                point,rep = sr.nr.auc_replicates(x,status[ii]=="visible",products[ii],draws,seed)
            else:
                point,rep = x.mean(0),sr.nr.bootstrap(x,products[ii],draws,seed)
            check(rep is not None and rep.shape==(draws,len(obs)) and np.isfinite(rep).all(), "paired draws")
            meta = dict(panel=part,metric=metric,subset=subset,n=len(ii),k=16,
                        products=len(set(products[ii])),draws=draws)
            lo,hi = np.quantile(rep,[.025,.975],axis=0)
            index = {key:i for i,key in enumerate(obs)}
            for (a,t,m,k,r),j in index.items():
                counts.append(dict(**meta,arch=a,train=t,mode=m,step=k,route=r,value=point[j],lo=lo[j],
                                   hi=hi[j],count=int(x[:,j].sum()) if binary else None))
                if k!=96:
                    continue
                h = index[a,t,m,192,r]
                delta = point[h]-point[j]
                lower,upper = sr.fc.ci(rep[:,h]-rep[:,j])
                up = down = None
                if binary:
                    diff = x[:,h]-x[:,j]
                    up,down = int((diff>0).sum()),int((diff<0).sum())
                    check(abs(delta-(up-down)/len(ii))<1e-12, "transition accounting")
                effects.append(dict(**meta,arch=a,train=t,mode=m,route=r,before=point[j],after=point[h],
                                    delta=delta,lo=lower,hi=upper,up=up,down=down))
    primary = [r for r in effects if r["train"]==r["route"] and
               (r["panel"],r["metric"],r["subset"])==("pooled","singles","visible")]
    return dict(primary=primary,effects=effects,counts=counts)


def parity(counts,prior):
    def key(r):
        return tuple(r[k] for k in ("panel","metric","subset","arch","train","mode","route"))
    index = {key(r):r for r in counts if r["step"]==192 and r["metric"] not in EXTRA}
    n = len(index)
    for old in prior:
        if old["step"]!="192":
            continue
        row = index.pop(key(old))
        for f in ("n","products","draws","k","value","lo","hi","count"):
            check((not old[f] and row[f] is None) or abs(float(old[f])-row[f])<1e-12,
                  "A13 final mismatch "+str(key(old))+" "+f)
    check(n and not index, "incomplete final table")
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight",action="store_true")
    mode.add_argument("--write-configs",action="store_true")
    mode.add_argument("--out",type=Path)
    args = p.parse_args()
    start = time.monotonic()
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and set(os.sched_getaffinity(0))<={34,35}, "CPU allocation")
    disk(1<<22)
    d = args.out
    if d:
        check(d.parent==ROOT/"scores" and d.resolve()==d and not d.exists() and not d.is_symlink(),"fresh scores")
    old,sources,specs = prepare()
    path = EXP/"configs"/(SPEC+".json")
    if args.write_configs and not path.exists():
        new(path,specs[96])
    check(path.resolve()==path and read(path)==specs[96], "midpoint plan")
    print(path,digest(path),flush=True)
    if args.write_configs:
        return
    steps = (192,96) if d else (192,)
    panels,obs,endpoints,meta = collect(old,sources,specs,steps)
    tables = analyze(panels,obs,steps)
    check(digest(PRIOR/"counts.csv")==old["outputs"]["counts.csv"], "final table digest")
    with (PRIOR/"counts.csv").open() as f:
        matched = parity(tables["counts"],csv.DictReader(f))
    print("A13 final rows verified",matched,"cache files",meta["cache_files"],flush=True)
    if not d:
        return
    check(len(tables["primary"])==8 and all(r["n"]==192 and r["products"]==24 for r in tables["primary"]),
          "primary coverage")
    tables["endpoints"] = endpoints
    modules = {n:digest(Path(__file__).with_name(n+".py")) for n in (*old["source"],"fit_null","specialist_midpoint")}
    arms = [dict(arch=a,train=t,mode=m,step=k,route=r,k=16,kq=16,kr=[16],
                 invalid=sum(v["invalid"] for v in items),greedy_conflicts=0)
            for (a,t,m,k,r),items in obs.items()]
    sr.vs.save(d,tables,dict(**meta,source=modules,arms=arms,command=sys.orig_argv,numpy=np.__version__,
               bootstrap=sr.fc.DRAWS,seed=sr.fc.SEED,checked_final_rows=matched,elapsed=time.monotonic()-start))
    print(d,digest(d/"summary.json"))


if __name__=="__main__":
    main()
