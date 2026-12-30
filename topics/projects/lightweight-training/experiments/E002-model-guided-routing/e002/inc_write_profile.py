"""V5. Compare natural responses in the write, the two residuals and intervening layers.

A ratio is undefined if any of its four doses is zero. Every contrast uses
the intersection of its paired samples and reports the actual denominator.
"""
import argparse
from collections import defaultdict
import csv
from itertools import product
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_response as v, inc_write_vision as vi
from .config import digest
from .inc_account import table
from .inc_fuse import read,require,sha
from .runlog import write_json

DOSES = ("mean_abs","median_abs")


def inputs(root,proof):
    ids,pairs,old,_ = v.inputs(root,proof)
    folder = root/"summary/write"
    meta = json.loads(read(folder/"audit.json",proof))
    raw = read(folder/"stages.csv",proof)
    require(meta["stage"]=="write01" and meta["manifest"]==v.X_MANIFEST and meta["n"]==len(ids)
            and meta["sha"]["stages.csv"]==sha(raw),"V5 provenance")
    data = {}
    row_ids = {}
    for z in csv.DictReader(raw.decode().splitlines(),strict=True):
        key = m,s,i,r = tuple(z[k] for k in ("model","support","pair_id","role"))
        tap,a = z["tap"],z["region"]
        d = tuple(float(z[k]) for k in DOSES)
        require(m in v.MODELS and s in v.SUPPORTS and r in v.ROLES and tap in vi.STAGES and a in v.REGIONS
                and pairs[i]["product"]==z["product"] and (key,tap,a) not in data
                and row_ids.setdefault((i,r),z["view_id"])==z["view_id"]
                and (tap not in v.TAPS or old[key,tap,a]==d[0]) and (tap!="h7" or d==(0.,0.)),
                "inconsistent physical record")
        data[key,tap,a] = d
    require(len(data)==len(ids)*8*2*len(vi.STAGES) and len(set(row_ids.values()))==len(ids)*2,"coverage")
    return ids,pairs,data


def contrast(x):
    require(x.ndim==3 and x.shape[1:]==(2,2) and np.all(x>=0) and np.isfinite(x).all(),"invalid dose")
    ok = (x>0).all((1,2))
    raw = v.responses(x[ok])
    stats = {}
    for k in ("Zv","Zn","delta","win","tie","W","T","P"):
        stats[k] = np.full(len(x),np.nan)
        stats[k][ok] = raw[k]
    return stats,ok


def compare(tabs,head,x,g,weights):
    ok = np.isfinite(x).all(axis=1)
    size = np.bincount(g[ok],minlength=weights.shape[1])
    n = weights@size
    sums = np.zeros((len(size),x.shape[1]))
    np.add.at(sums,g[ok],x[ok])
    good = n>0
    valid = int(good[1:].sum())
    if not good[0]:
        return
    y = (weights[good]@sums)/n[good,None]
    limits = np.percentile(y[1:],[2.5,97.5],axis=0) if valid else [[""]*x.shape[1]]*2
    for j,k in enumerate(("Zv","Zn","delta","win","tie","W","T","P")):
        tabs["profile"].append(dict(**head,metric=k,n=n[0],products=int((size>0).sum()),draws=valid,
                                    value=y[0,j],lo=limits[0][j],hi=limits[1][j]))


def transitions():
    for i in vi.GLOBAL:
        yield f"res{i}",f"write{i}"
        yield f"h{i}",f"res{i}"
        yield f"h{i}",f"write{i}"
        if i>8:
            yield f"h{i-1}",f"h{i-8}"
            yield f"h{i}",f"h{i-1}"
            yield f"h{i}",f"h{i-8}"
    yield "norm","h32"
    yield "z","norm"
    yield "z","h32"
    for i in vi.GLOBAL:
        yield "z",f"write{i}"
        if i!=32:
            yield "z",f"h{i}"


def analyze(ids,pairs,data,draws=v.DRAWS):
    products = sorted({pairs[i]["product"] for i in ids})
    g = np.array([products.index(pairs[i]["product"]) for i in ids])
    weights = v.bootstrap(len(products),draws,v.SEED)
    tabs = defaultdict(list)
    for s,(j,dose) in product(v.SUPPORTS,enumerate(DOSES)):
        by = {}
        for tap in vi.STAGES:
            for m in v.MODELS:
                x = np.array([[[data[(m,s,i,r),tap,a][j] for a in v.REGIONS] for r in v.ROLES] for i in ids])
                vals,ok = contrast(x)
                by[m,tap] = np.column_stack(tuple(vals.values()))
                tabs["zeros"].append(dict(model=m,support=s,dose=dose,tap=tap,n=len(x),defined=int(ok.sum()),
                    **{k+"_zero":int((x[:,a,b]==0).sum()) for a,r in enumerate("VN")
                       for b,c in enumerate("TP") for k in [c+r]},
                    **{k:float(x[:,a,b].mean()) for a,r in enumerate("VN")
                       for b,c in enumerate("TP") for k in [c+r]}))
            by["ad-qwen",tap] = by["ad",tap]-by["qwen",tap]
        for m in (*v.MODELS,"ad-qwen"):
            base = dict(model=m,support=s,dose=dose)
            for t in vi.STAGES:
                compare(tabs,dict(**base,tap=t,minus=""),by[m,t],g,weights)
            for a,b in transitions():
                compare(tabs,dict(**base,tap=a,minus=b),by[m,a]-by[m,b],g,weights)
    return tabs


def save(root,out):
    require(__debug__ and out==root/"summary/write-profile" and not out.exists(),"fresh profile")
    proof = {}
    tabs = analyze(*inputs(root,proof))
    out.mkdir()
    for k,rows in tabs.items():
        table(out/(k+".csv"),rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),module=digest(__file__),root=str(root),
        manifest=v.X_MANIFEST,modules={str(m.__file__):digest(m.__file__) for m in (v,vi)},inputs=proof,
        stage="write-profile",n=351,draws=v.DRAWS,seed=v.SEED,
        sha={p.name:digest(p) for p in out.glob("*.csv")},
        scope="Natural endpoints only. Per-row entrywise absolute change then mean or median over U. "
              "For each comparison require all four positive doses for each model/tap involved. "
              "h32 before merger normalization. Descriptive, no stage selection."))
    print(out,{k:len(vs) for k,vs in tabs.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    save(**vars(p.parse_args()))
