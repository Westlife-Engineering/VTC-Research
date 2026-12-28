"""A9c: batch concentration in verified training logs. No evaluation or parameter writes."""
import argparse
import csv
from itertools import product, combinations
import os
from pathlib import Path
import sys

import numpy as np

from . import seed_training as st
from .fit_choice import save
from .locks import ROOT, digest
from .records import EXP, new, read
from .score_io import check

PLAN = "2ccc849086afc22e4aa99a9aa883bb92f3eaf7ea4b39939f9a6dfc16b8095c4f"


def trajectory(rows, audit, key):
    label=st.owner(*key)
    a,m,s=key
    check(len(rows)==384 and audit["steps"]==384 and (audit["arch"],audit["mode"],audit["seed"])==key,
          "training grid")
    series=[]
    for i,r in enumerate(rows):
        check(r["label"]==label and (r["arch"],r["mode"],int(r["seed"]))==(a,m,s)
              and int(r["step"])==i+1 and float(r["lr"])==st.ft.LR,"step order or rate")
        series.append({k:(int(r[k]) if k=="step" else float(r[k])) for k in st.ft.METRICS})
    check(st.state_hash(series)==audit["updates"],"update values")
    g,ce,t=np.array([[float(r[k]) for r in rows] for k in ("grad","ce","seconds")])
    check(all(np.isfinite(v).all() and np.all(v>0) for v in (g,ce,t)), "non-positive training data")
    return g.reshape(4,96),ce.reshape(4,96),t.reshape(4,96)


def detrend(g):
    check(g.shape==(96,) and np.all(g>0) and np.isfinite(g).all(),"expected 96 positive norms")
    a=np.log(g).reshape(8,12)
    return (a-a.mean(1,keepdims=True)).ravel()


def high(g):
    return set(np.argsort(-g,kind="stable")[:10].tolist())


def paired(g,h):
    x,y=map(detrend,(g,h))
    norm=np.linalg.norm(x)*np.linalg.norm(y)
    return dict(corr=float(x@y/norm) if norm>1e-20 else None,common=len(high(g)&high(h)))


def segment(g,cap):
    check(g.shape==(96,) and np.isfinite(g).all() and np.all(g>0) and
          np.isfinite(cap) and cap>0,"segment and cap")
    energy=g*g
    q=energy/energy.sum()
    return dict(median=np.median(g),maximum=g.max(),max_index=int(g.argmax())+1,
                rms=np.sqrt(energy.mean()),top10=np.sort(q)[-10:].sum(),
                effective=1./(q@q),cap=cap,above=int((g>cap).sum()),
                removed=1-np.minimum(g,cap).dot(np.minimum(g,cap))/energy.sum())


def analyze(data):
    points,overlap=[],[]
    for a,m in product(st.NETS,st.MODES):
        for seed in st.SEEDS:
            gs,loss,seconds=data[a,m,seed]
            cap=np.quantile(gs[0],.95)
            for i,g in enumerate(gs):
                points.append(dict(arch=a,mode=m,seed=seed,end=(i+1)*96,ce=loss[i].mean(),
                                   seconds=seconds[i].sum(),**segment(g,cap)))
            overlap.append(dict(arch=a,mode=m,axis="time",seed=seed,second_seed=seed,
                                before=192,after=384,**paired(gs[1],gs[3])))
        for i in range(4):
            for p,q in combinations(st.SEEDS,2):
                overlap.append(dict(arch=a,mode=m,axis="seed",seed=p,second_seed=q,
                                    before=(i+1)*96,after=(i+1)*96,
                                    **paired(data[a,m,p][0][i],data[a,m,q][0][i])))
    return points,overlap


def load(path,sha):
    check(path.resolve()==path and path.parent==ROOT/"scores" and digest(path/"summary.json")==sha,
          "training receipt")
    summary=read(path/"summary.json")
    check(not summary["preflight"] and summary["modules"]==st.modules() and
          summary["preregistration"]==st.PLAN and summary["configs"]==st.CONFIGS and
          all(digest(path/k)==h for k,h in summary["outputs"].items()),"training evidence")
    with (path/"steps.csv").open() as stream:
        rows=list(csv.DictReader(stream))
    out={}
    for key in product(st.NETS,st.MODES,st.SEEDS):
        name=st.owner(*key)
        report=summary["runs"][name]
        out[key]=trajectory([r for r in rows if r["label"]==name],report,key)
    for a,s in product(st.NETS,st.SEEDS):
        for n in (0,1):
            check(np.array_equal(out[a,"original",s][n][0],out[a,"repeat",s][n][0]),"prefix")
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training",type=Path,required=True)
    p.add_argument("--sha256",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    d=a.out
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES")=="" and d.resolve()==d
          and d.parent==ROOT/"scores" and d.name.startswith("a9c-") and not d.exists(),"fresh CPU output")
    for root in (EXP/"records",ROOT/"scores/a9c-prereg"):
        check(digest(root/"SEED-GRADIENT.md")==PLAN,"plan changed")
    points,overlap=analyze(load(a.training,a.sha256))
    d.mkdir()
    save(d,"segments",points)
    save(d,"alignment",overlap)
    new(d/"summary.json",dict(command=sys.orig_argv,source=a.sha256,plan=PLAN,code=digest(Path(__file__)),
        outputs={f.name:digest(f) for f in sorted(d.iterdir())},numpy=np.__version__))
    print(d,digest(d/"summary.json"))


if __name__=="__main__":
    main()
