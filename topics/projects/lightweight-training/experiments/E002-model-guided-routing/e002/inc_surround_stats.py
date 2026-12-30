"""Y A9. Same 576 slots, geometry-specific peripheral values or coordinates.

Inputs are indexed by the physical anchors. cc contains just 12 distinct values
and 12 positions. The new copies are real causal slots; rows are not free.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shlex
import sys
import numpy as np
from . import inc_stats
from .config import digest
from .inc_account import table
from .inc_score import folds
from .runlog import write_json

MODES = ("core12", "cc", "cp", "pc", "pp")
REFERENCES = ("pool", "full")
OUTCOMES = ("hits","fp","rank","both_binary","batch_hit10","batch_fp10","batch_hit5","batch_fp5")
METRICS = ("D","C","within_auc","camera_auc","batch_within_auc",*OUTCOMES)
SOURCES = (("cc","core12"),("pc","cc"),("pp","cp"),("cp","cc"),("pp","pc"),
           ("pp","core12"),("pp","cc"),("cp","core12"),("pc","core12"))


def decompose(x):
    """The cc→pp joint change equals two simple effects plus the interaction."""
    assert set(x)==set(MODES)
    out={a+"-"+b:x[a]-x[b] for a,b in SOURCES}
    out["binding"]=out["pp-cp"]-out["pc-cc"]
    assert np.allclose(out["binding"],out["pp-pc"]-out["cp-cc"],atol=1e-12,rtol=0)
    terms=out["cc-core12"]+out["pc-cc"]+out["cp-cc"]+out["binding"]
    assert np.allclose(terms,out["pp-core12"],atol=1e-12,rtol=0)
    return out


def effects(values):
    by={ref:decompose({a:values[a,ref] for a in MODES}) for ref in REFERENCES}
    vertical={a:values[a,"full"]-values[a,"pool"] for a in MODES}
    changes=decompose(vertical)
    for name,x in changes.items():
        assert np.allclose(x,by["full"][name]-by["pool"][name],atol=1e-12,rtol=0)
    return {**by,"support":vertical,"interaction":changes}


def events(rows, pids, g, labels):
    seq=[rows[k] for k in pids]
    nums=lambda key: np.asarray([float(z[key]) for z in seq])
    v,n=nums("v"),nums("n")
    out={"hits":np.asarray([s["V_binary_pred"]=="Yes" for s in seq]),
         "fp":np.asarray([s["N_binary_pred"]=="Yes" for s in seq]),
         "rank":v>n, "both_binary":nums("both_binary").astype(bool)}
    for alpha in (10,5):
        tp=np.zeros(len(pids),bool)
        fp=np.zeros(len(pids),bool)
        for label in sorted(set(labels)):
            take=labels==label
            hit,false,_=folds(v[take],n[take],g[take],alpha/100.)
            tp[take],fp[take]=hit,false
        out["batch_hit"+str(alpha)]=tp
        out["batch_fp"+str(alpha)]=fp
    return out


def delta(x):
    assert x.ndim==1 and np.isfinite(x).all()
    lo,hi=np.quantile(x[1:],[.025,.975])
    return dict(value=float(x[0]),lo=float(lo),hi=float(hi))


def load_cases(root, hashes):
    def use(path, signature=None):
        path=root/path
        key=str(path)
        h=digest(path)
        assert hashes.setdefault(key,h)==h and (signature is None or signature==h)
        return path
    def cases(folder,arms=()):
        meta=json.loads(use(f"summary/{folder}/audit.json").read_bytes())
        path=use(f"summary/{folder}/cases.csv",meta["sha"]["cases.csv"])
        return inc_stats.read(path,arms)
    names={(a,r,i):a+"."+r+suffix for a in MODES for r in REFERENCES
           for i,suffix in enumerate(("",".r2"),1)}
    data=cases("surround")
    assert set(data)==set(names.values())
    reference={k:name.replace("pp.","full.") for k,name in names.items() if k[0] in ("pp","core12")}
    previous=cases("corners",set(reference.values()))
    pids=sorted(next(iter(data.values())))
    assert len(pids)==720
    batches={}
    for i in range(1,5):
        split=json.loads(use(f"config/expand_{i}.json").read_bytes())
        assert len(set(split))==len(split)==180 and set(split).isdisjoint(batches)
        batches.update({k:i for k in split})
    assert sorted(batches)==pids
    base=data[names["core12","pool",1]]
    for k,name in names.items():
        assert sorted(data[name])==pids
        for pid in pids:
            z=data[name][pid]
            assert all(z[t]==base[pid][t] for t in ("product","camera","code","bin"))
            if k in reference:
                old=previous[reference[k]][pid]
                assert all(z[t]==old[t] for t in ("V_binary_pred","N_binary_pred","v","n","D","C","rank"))
    expected={}
    for i in (1,2):
        meta=json.loads(use(f"summary/corners/interaction{i}.json").read_bytes())
        assert meta["cases"]==hashes[str(root/"summary/corners/cases.csv")] and meta["factors"]=="QR"
        with use(f"summary/corners/interaction{i}.csv",meta["table"]).open() as f:
            for z in csv.DictReader(f):
                if z["contrast"]=="QR":
                    expected[i,z["metric"]]=z
    return {k:data[n] for k,n in names.items()}, pids,batches,expected


def estimate(data,pids,batches,expected):
    base=data["core12","pool",1]
    products,g=np.unique([base[k]["product"] for k in pids],return_inverse=True)
    assert len(products)==18
    labels=np.asarray([batches[k] for k in pids])
    weights=inc_stats.bootstrap(len(products),4000,42)
    main,contrasts,flips,clusters=[],[],[],[]
    for i in (1,2):
        allrows={}
        for a in MODES:
            for b in REFERENCES:
                rows=data[a,b,i]
                dist,groups,sizes=inc_stats.results(rows,pids,g,weights,batches=batches)
                calls=events(rows,pids,g,labels)
                for metric in METRICS:
                    assert sizes[metric]==len(pids)
                    row=dict(support=f"R{i}",mode=a,reference=b,metric=metric,n=len(pids),**delta(dist[metric]))
                    if metric in calls:
                        assert abs(calls[metric].mean()-row["value"])<1e-12
                        row.update(count=int(calls[metric].sum()))
                    main.append(row)
                allrows[a,b]=dist,calls,groups
        for m in METRICS:
            diffs=effects({k:v[0][m] for k,v in allrows.items()})
            group_diffs=effects({k:v[2][m] for k,v in allrows.items()})
            for factor,v in diffs.items():
                for test,x in v.items():
                    ag=group_diffs[factor][test]
                    assert abs(x[0]-ag.mean())<1e-12
                    rec=dict(support=f"R{i}",reference=factor,contrast=test,metric=m,n=len(pids),
                             positive=int((ag>1e-12).sum()),negative=int((ag< -1e-12).sum()),**delta(x))
                    contrasts.append(rec)
                    if factor=="interaction" and test=="pp-core12":
                        old=expected[i,m]
                        assert int(old["n"])==len(pids) and int(old["draws"])==4000
                        for t in ("value","lo","hi"):
                            assert abs(float(old[t])-rec[t])<1e-10,(t,m,old,rec)
                    for j,product in enumerate(products):
                        clusters.append(dict(support=f"R{i}",reference=factor,contrast=test,metric=m,
                                             product=product,value=float(ag[j])))
            if m in OUTCOMES:
                pairs=[((a,b),(c,b),b,a+"-"+c) for a,c in SOURCES for b in REFERENCES]
                pairs.extend(((a,"full"),(a,"pool"),"support",a) for a in MODES)
                for left,right,factor,test in pairs:
                    x=allrows[left][1][m]
                    y=allrows[right][1][m]
                    assert abs(x.mean()-y.mean()-diffs[factor][test][0])<1e-12
                    flips.append(dict(support=f"R{i}",reference=factor,contrast=test,metric=m,n=len(pids),
                                      baseline=int(y.sum()),proposed=int(x.sum()),
                                      gained=int(np.sum(x&~y)),lost=int(np.sum(y&~x))))
    return {"main":main,"effects":contrasts,"flips":flips,"products":clusters}


def run(root,out):
    hashes={}
    tables=estimate(*load_cases(root,hashes))
    out.mkdir(parents=True,exist_ok=False)
    checks={}
    for name,rows in tables.items():
        path=out/(name+".csv")
        table(path,rows)
        checks[path.name]=digest(path)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),inputs=hashes,sha=checks,
               source={str(Path(m)):digest(Path(m)) for m in
                       (__file__,inc_stats.__file__,Path(__file__).with_name("inc_score.py"))},
               draws=4000,seed=42,a8_control_fields=2*len(METRICS)*3,passed=True))
    print(out, {k:len(v) for k,v in tables.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    options=p.parse_args()
    run(options.root.resolve(),options.out.resolve())
