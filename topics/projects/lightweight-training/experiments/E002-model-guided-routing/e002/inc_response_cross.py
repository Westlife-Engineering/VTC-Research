"""V3. Can the native magnitude track AD's paired separation response? X discovery only."""
import argparse
from collections import defaultdict
import csv
from itertools import product
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_response as v
from .config import digest
from .inc_account import table
from .inc_fuse import read,require,sha
from .runlog import write_json

TARGETS = ("E_D","E_rank","E_yes")
SCORES = ("delta","logT","logP")


def index(rows):
    pairs,arrays = {},{}
    for z in rows:
        key = i,s,h,m = tuple(z[k] for k in ("pair_id","support","tap","model"))
        require(i and s in v.SUPPORTS and h in v.TAPS and m in v.MODELS and key not in arrays,"case")
        c = {k:z[k] for k in ("product","bin","batch","camera","code","same_p")}
        require(pairs.setdefault(i,c)==c,"pair")
        a = {k:float(z[k]) for k in ("Tv","Tn","Pv","Pn","delta","W",*TARGETS)}
        require(np.isfinite(list(a.values())).all() and min(a[k] for k in ("Tv","Tn","Pv","Pn"))>0,"positive")
        a.update(logT=np.log(a["Tv"]/a["Tn"]),logP=np.log(a["Pv"]/a["Pn"]))
        require(abs(a["delta"]-(a["logT"]-a["logP"]))<1e-12 and
                a["W"]==.5+.5*np.sign(a["delta"]),"response")
        arrays[key]=a
    ids = sorted(pairs)
    require(len(arrays)==len(ids)*12 and ids,"crossing")
    data = {(s,h,m,k):np.array([arrays[i,s,h,m][k] for i in ids])
            for s,h,m,k in product(v.SUPPORTS,v.TAPS,v.MODELS,(*TARGETS,*SCORES,"W"))}
    for s,m,k,h in product(v.SUPPORTS,v.MODELS,TARGETS,v.TAPS):
        require(np.array_equal(data[s,h,m,k],data[s,"z",m,k]),"different readout")
    return ids,pairs,data


def add(g,w,x):
    return w@np.bincount(g,weights=x,minlength=w.shape[1])


def covariance(g,w,x,y):
    """Inputs are already centered within retained products."""
    return add(g,w,x*y)


def divide(x,d):
    return np.divide(x,d,out=np.full_like(d,np.nan,dtype=float),where=d>0)


def center(g,w,x):
    n = np.bincount(g,minlength=w.shape[1])
    return x-(np.bincount(g,weights=x,minlength=len(n))[g]/n[g])


def moments(g,w,a,b,y,z):
    """Simultaneous draws of raw and standardized differences, with a common reader scale per column."""
    a,b,y,z = (center(g,w,x) for x in (a,b,y,z))
    inner = lambda l,r:covariance(g,w,l,r)
    aa,bb,ab,yy,zz,yz = (inner(l,r) for l,r in ((a,a),(b,b),(a,b),(y,y),(z,z),(y,z)))
    sa,sb,sy,sz = map(np.sqrt,(aa,bb,yy,zz))
    ra,rb = {},{}
    vals = dict(signal_corr=divide(ab,sa*sb),reader_corr=divide(yz,sy*sz))
    for t,k,sd in ((y,"ad",sy),(z,"qwen",sz)):
        xa,xb = inner(a,t),inner(b,t)
        ra[k],rb[k] = divide(xa,sa*sd),divide(xb,sb*sd)
        ds = np.sqrt(np.maximum(2.-2.*vals["signal_corr"],0.))
        dr = np.sqrt(np.maximum(inner(a-b,a-b),0.))
        vals.update({f"ad_to_{k}":ra[k],f"qwen_to_{k}":rb[k],
             f"rawdiff_to_{k}":divide(xa-xb,dr*sd),
             f"stddiff_to_{k}":divide(ra[k]-rb[k],ds),
             f"ad_minus_qwen_to_{k}":ra[k]-rb[k]})
    vals.update(qwen_to_ad_minus_own=rb["ad"]-rb["qwen"],ad_to_ad_minus_cross=ra["ad"]-ra["qwen"],
                own_diff=ra["ad"]-rb["qwen"])
    return vals


def item(head,k,x):
    ok = np.isfinite(x[1:])
    q = np.quantile(x[1:][ok],[.025,.975]) if np.any(ok) else ("","")
    return dict(**head,stat=k,draws=int(ok.sum()),value=x[0] if np.isfinite(x[0]) else "",lo=q[0],hi=q[1])


def analyze(ids,pairs,data,draws=v.DRAWS):
    tabs = defaultdict(list)
    products = sorted({p["product"] for p in pairs.values()})
    groups = np.array([products.index(pairs[i]["product"]) for i in ids])
    w = v.bootstrap(len(products),draws,v.SEED).astype(float)
    masks = dict(all=np.ones(len(ids),bool))
    for k,q in (("same_p","1"),("bin","tiny"),("code","QS")):
        masks[k if k=="same_p" else q] = np.array([pairs[i][k]==q for i in ids])
    for name,mask in masks.items():
        if not mask.any():
            continue
        g = groups[mask]
        count = add(g,w,np.ones(len(g)))
        for s in v.SUPPORTS:
            base = dict(stratum=name,support=s,n=len(g),products=len(set(g)))
            def x(m,k,h="z"):
                return data[s,h,m,k][mask]
            ranking = {}
            for h in v.TAPS:
                ad,qn = (x(m,"W",h) for m in v.MODELS)
                ranking[h] = divide(add(g,w,ad-qn),count)
            for h in v.TAPS[:-1]:
                gap = ranking["z"]-ranking[h]
                tabs["stage"].append(item(base,"z_minus_"+h,gap))
            for t,k in product(TARGETS,SCORES):
                res = moments(g,w,x("ad",k),x("qwen",k),x("ad",t),x("qwen",t))
                for metric,arr in res.items():
                    tabs["corr"].append(item(dict(**base,signal=k,reader=t),metric,arr))
            # These are strata of paired effects, not selected examples of a successful model.
            left,right = (x(m,"W")>.5 for m in v.MODELS)
            for a,b in product((0,1),repeat=2):
                sl = (left==a)&(right==b)
                group = dict(**base,ad=a,qwen=b,selected=int(sl.sum()))
                for m in v.MODELS:
                    for k in TARGETS:
                        z = x(m,k)[sl]
                        tabs["signs"].append(dict(**group,reader=m,metric=k,above=int((z>0).sum()),
                            below=int((z<0).sum()),tied=int((z==0).sum()),mean=float(z.mean()) if len(z) else ""))
    rows = {(d["stat"],d["support"]):d for d in tabs["corr"] if
                d["stratum"]=="all" and d["signal"]=="delta" and d["reader"]=="E_D"}
    def passes(k):
        return all(d["lo"]!="" and d["lo"]>0 for d in (rows[k,s] for s in v.SUPPORTS))
    first,gap = passes("qwen_to_ad"),passes("qwen_to_ad_minus_own")
    tabs["decision"].append(dict(first=int(first),gap=int(gap),passed=int(first and gap)))
    return tabs


def run(root,out):
    require(__debug__ and out==root/"summary/response-cross" and not out.exists(),"fresh V3")
    f = root/"summary/response"
    proof = {}
    meta = json.loads(read(f/"audit.json",proof))
    raw = read(f/"cases.csv",proof)
    require(meta["manifest"]==v.X_MANIFEST and meta["module"]==digest(v.__file__) and
            meta["sha"]["cases.csv"]==sha(raw) and meta["n"]==351 and meta["stage"]=="response","V2 inputs")
    ids,pairs,data = index(csv.DictReader(raw.decode().splitlines()))
    require(len(ids)==351 and len({z["product"] for z in pairs.values()})==18,"X coverage")
    tabs = analyze(ids,pairs,data)
    out.mkdir()
    for k,rows in tabs.items():
        table(out/(k+".csv"),rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),root=str(root),inputs=proof,
        manifest=v.X_MANIFEST,n=351,stage="response-cross",module=digest(__file__),
        modules={k:digest(Path(__file__).with_name(k+".py")) for k in
                ("inc_response","inc_fuse","inc_fuse_stats","inc_account","runlog","config")},
        sha={f.name:digest(f) for f in out.glob("*.csv")},decision=tabs["decision"],draws=v.DRAWS,seed=v.SEED,
        inference="Post-hoc X. Pooled correlations after within-product centering (recenter inside each "
         "stratum). Paired draws of whole products. Standardized differences use draw-specific scales. "
         "Omit degenerate draws only in affected columns. AD and Qwen compared in the same cohort. "
         "Absolute effect sizes do not share a common model scale. Signs classify zero as nonpositive."))
    print(out,tabs["decision"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    run(**vars(p.parse_args()))
