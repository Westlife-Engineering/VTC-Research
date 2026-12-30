"""V2. Pair-specific magnitude of the response to T relative to P, and reader preference.

This is a post-hoc mechanistic analysis on accepted S9 observations. The
interventions use labels. No window or readout is picked by this code.
"""
import argparse
from collections import defaultdict
import csv
from itertools import product
import json
import math
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_isolate_input as geometry
from .config import digest
from .inc_account import table
from .inc_cascade import X_MANIFEST
from .inc_fuse import read,require,sha
from .inc_fuse_stats import bootstrap
from .runlog import write_json


MODELS = ("ad","qwen")
SUPPORTS = ("R1","R2")
TAPS = ("h16","h24","z")
REGIONS = ("t","p")
ROLES = ("visible","normal")
SEED,DRAWS = 42,4000


def inputs(root,proof):
    base = root/"summary/isolate"
    meta = json.loads(read(base/"audit.json",proof))
    require(meta["n"]==351 and meta["stage"]=="isolate01" and meta["manifest"]==X_MANIFEST and
            meta["effective"] and meta["source"]==str(root/"dataset"),"S9 audit")
    for k in ("MANIFEST.sha256","items.jsonl"):
        read(root/"dataset/data"/k,proof)
    read(root/"summary/isolate-input/audit.json",proof)
    read(root/"summary/isolate-input/inputs.jsonl",proof)
    geom = geometry.index(root)
    items = {d["view_id"]:d for d in map(json.loads,(root/"dataset/data/items.jsonl").read_bytes().splitlines())}
    ids = sorted(i for (i,s),d in geom.items() if s=="R1" and d["eligible"])
    require(len(ids)==351 and len(items)==720,"S9 cohort")
    pairs = {i:dict(product=geom[i,"R1"]["product"],camera=geom[i,"R1"]["camera"],
                    code=geom[i,"R1"]["pair_code"],bin=geom[i,"R1"]["pair_bin"],batch=geom[i,"R1"]["batch"],
                    same_p=int(geom[i,"R1"]["placebo"]==geom[i,"R2"]["placebo"])) for i in ids}

    def checked(name):
        rows = read(base/name,proof)
        require(meta["sha"][name]==sha(rows),"S9 table")
        for z in csv.DictReader(rows.decode().splitlines()):
            m,s,i,g = (z[k] for k in ("model","support","pair_id","role"))
            trial = geom[i,s]
            v = items[z["view_id"]]
            require(m in MODELS and s in SUPPORTS and i in pairs and g in ROLES and
                    v["pair_id"]==i and v["role"]==g and v["product"]==pairs[i]["product"] and
                    trial["eligible"] and trial["truth"]==geom[i,"R1"]["truth"] and
                    int(z["n_windows"])==len(trial["truth"]) and int(z["n_readable"])==len(trial["readable"]),
                    "cohort or geometry drift")
            yield (m,s,i,g),trial,z

    dose,rows = {},{}
    for key,trial,z in checked("technical.csv"):
        if z["contrast"]!="cut_vs_reorder":
            continue
        tap,region = z["tap"],z["arm"]
        d = float(z["mean_abs"])
        cells = trial["readable"]
        bits = int(z["bitmap"],16)
        require(tap in TAPS and region in REGIONS and (key,tap,region) not in dose and
                bits.bit_count()==int(z["changed_cells"]) and not bits & ~sum(1<<t for t in cells)
                and 0<d<=float(z["max_abs"])<math.inf,"dose coverage")
        dose[key,tap,region] = d
    for key,trial,z in checked("cases.csv"):
        m,s,i,role = key
        if z["route"]!=("ad" if m=="ad" else "full") or z["cell"] in ("00","a"):
            continue
        cell = z["cell"]
        require(cell in ("t","p","rt","rp") and (key,cell) not in rows and int(z["rows_ref"])==576 and
                json.loads(z["query_cells"])==trial["readable"] and math.isfinite(float(z["m"])) and
                all(z[k]==pairs[i][k] for k in ("product","camera","code","bin","batch")),"wrong readout")
        rows[key,cell] = float(z["m"]),int(z["yes"])
    require(len(rows)==351*8*4 and len(dose)==351*8*6,"endpoint coverage")
    return ids,pairs,dose,rows


def sign(x):
    return (x>0).astype(float)+.5*(x==0)


def responses(A):
    """Last axes are [V, N] and [T, P], before any pooling."""
    require(A.ndim==3 and A.shape[1:]==(2,2) and np.isfinite(A).all() and np.all(A>0),"bad dose")
    log = np.log(A)
    t,p = log[:,:,0],log[:,:,1]
    z = np.log(A[:,:,0]/A[:,:,1])
    delta = z[:,0]-z[:,1]
    out = dict(Zv=z[:,0],Zn=z[:,1],delta=delta,win=(delta>0).astype(float),tie=(delta==0).astype(float),
               W=sign(delta),T=sign(t[:,0]-t[:,1]),P=sign(p[:,0]-p[:,1]),
               Tv=A[:,0,0],Tn=A[:,1,0],Pv=A[:,0,1],Pn=A[:,1,1])
    require(np.allclose(out["delta"],(t[:,0]-t[:,1])-(p[:,0]-p[:,1]),atol=1e-12),"orientation")
    return out


def reading(ids,rows,m,s):
    def arm(a):
        x = np.array([[rows[(m,s,i,r),a] for r in ROLES] for i in ids])
        v,n = x[:,0,0],x[:,1,0]
        return np.column_stack((v-n,(v>n).astype(float),x[:,0,1]-x[:,1,1]))
    net = (arm("rt")-arm("t"))-(arm("rp")-arm("p"))
    return {k:net[:,j] for j,k in enumerate(("E_D","E_rank","E_yes"))}


def summarize(tabs,labels,arrays,g,products,weights,subset,mask):
    size = np.bincount(g[mask],minlength=len(products))
    mat = np.column_stack(arrays)
    require(np.isfinite(mat).all(),"bad contrast")
    sums = np.zeros((len(size),mat.shape[1]))
    np.add.at(sums,g[mask],mat[mask])
    den = weights@size
    keep = den>0
    if not keep[0]:
        return
    x = (weights[keep]@sums)/den[keep,None]
    lo,hi = np.percentile(x[1:],[2.5,97.5],axis=0)
    for j,k in enumerate(labels):
        head = dict(stratum=subset,metric=k,n=int(den[0]),products=int((size>0).sum()),draws=len(x)-1)
        tabs["main"].append(dict(head,value=x[0,j],lo=lo[j],hi=hi[j]))
        if subset=="all":
            for p,name in enumerate(products):
                require(size[p]>0,"missing product")
                tabs["product"].append(dict(product=name,metric=k,n=size[p],value=sums[p,j]/size[p]))


def centered(x,g):
    return x-(np.bincount(g,weights=x)/np.bincount(g))[g]


def correlation(x,y,g,weights):
    a,b = centered(x,g),centered(y,g)
    num,xx,yy = [weights@np.bincount(g,weights=arr) for arr in (a*b,a*a,b*b)]
    ok = (xx>0)&(yy>0)
    if not ok[0] or ok.sum()<2:
        return dict(value="",lo="",hi="",draws=int(ok[1:].sum()))
    r = num[ok]/np.sqrt(xx[ok]*yy[ok])
    lo,hi = np.percentile(r[1:],[2.5,97.5])
    return dict(value=r[0],lo=lo,hi=hi,draws=len(r)-1)


def analyze(ids,pairs,dose,rows,draws=DRAWS):
    tabs = defaultdict(list)
    products = sorted({pairs[i]["product"] for i in ids})
    g = np.array([products.index(pairs[i]["product"]) for i in ids])
    weights = bootstrap(len(products),draws,SEED)
    masks = {"all":np.ones(len(ids),bool)}
    for field,term in (("bin","tiny"),("code","QS"),("same_p",1)):
        masks[field if field=="same_p" else term] = np.array([pairs[i][field]==term for i in ids])
    for s,tap in product(SUPPORTS,TAPS):
        by = {}
        for m in MODELS:
            x = np.array([[[dose[(m,s,i,r),tap,a] for a in REGIONS] for r in ROLES] for i in ids])
            z = by[m] = responses(x)
            obs = reading(ids,rows,m,s)
            head = dict(model=m,support=s,tap=tap)
            for j,i in enumerate(ids):
                tabs["cases"].append(dict(pair_id=i,**pairs[i],**head,
                    **{k:v[j] for k,v in {**z,**obs}.items()}))
            for metric,x in obs.items():
                tabs["association"].append(dict(**head,metric=metric,**correlation(z["delta"],x,g,weights)))
            match = z["delta"]>0
            for label,mask in (("Z_positive",match),("Z_other",~match)):
                vals = obs["E_D"][mask]
                tabs["orientation"].append(dict(**head,group=label,n=len(vals),positive=int((vals>0).sum()),
                    zero=int((vals==0).sum()),negative=int((vals<0).sum())))
            subsets = dict(masks,Z_positive=match,Z_other=~match)
            for label,mask in subsets.items():
                data = {**z,**obs}
                temp = defaultdict(list)
                summarize(temp,list(data),list(data.values()),g,products,weights,label,mask)
                for name,records in temp.items():
                    tabs[name].extend(dict(**head,**d) for d in records)
        a,b = by["ad"],by["qwen"]
        for label,mask in masks.items():
            temp = defaultdict(list)
            data = {k:a[k]-b[k] for k in ("delta","win","W","T","P")}
            data["greater"] = sign(a["delta"]-b["delta"])
            summarize(temp,list(data),list(data.values()),g,products,weights,label,mask)
            for name,records in temp.items():
                tabs[name].extend(dict(support=s,tap=tap,model="ad-qwen",**d) for d in records)
        w,u = (z["delta"]>0 for z in (a,b))
        tabs["overlap"].append(dict(support=s,tap=tap,n=len(ids),both=int((w&u).sum()),
            ad_only=int((w&~u).sum()),qwen_only=int((u&~w).sum()),neither=int((~u&~w).sum()),
            **correlation(a["delta"],b["delta"],g,weights)))
    main = {(d["model"],d["support"],d["metric"]):d for d in tabs["main"]
            if d["stratum"]=="all" and d["tap"]=="z"}
    for m in MODELS:
        checks = dict(size=min(main[m,s,"W"]["value"] for s in SUPPORTS)>=.55,
            above_half=min(main[m,s,"W"]["lo"] for s in SUPPORTS)>.5,
            direct=min(main[m,s,"T"]["value"] for s in SUPPORTS)>.5)
        larger = min(main["ad-qwen",s,"W"]["lo"] for s in SUPPORTS)>0
        flags = dict(**checks,candidate=checks["size"] and checks["above_half"],
                     higher_ad=m=="ad" and all(checks.values()) and larger)
        tabs["decision"].append(dict(model=m,**{k:int(v) for k,v in flags.items()}))
    return tabs


def save(root,out):
    require(__debug__ and out==root/"summary/response" and not out.exists(),"fresh V2")
    proof = {}
    tabs = analyze(*inputs(root,proof))
    require(all(digest(f)==v for f,v in proof.items()),"input drift")
    out.mkdir()
    for k,rows in tabs.items():
        table(out/(k+".csv"),rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),root=str(root),inputs=proof,
        manifest=X_MANIFEST,stage="response",n=351,draws=DRAWS,seed=SEED,module=digest(__file__),
        modules={k:digest(Path(__file__).with_name(k+".py")) for k in
            ("inc_isolate_input","inc_cascade","inc_fuse","inc_fuse_stats","inc_account","config","runlog")},
        sha={f.name:digest(f) for f in out.glob("*.csv")},decision=tabs["decision"],
        inference="S9 X, exposed. Pair-weighted, paired whole-product draws for all columns. Non-empty draws "
                  "only. Z=log(mean_abs T)-log(mean_abs P). delta=Z(V)-Z(N). W counts ties by half. "
                  "greater compares the paired deltas of AD and Qwen. Conditional E metrics on full U are "
                  "descriptive. Correlations center within product and resample products with multiplicity. "
                  "Absolute magnitudes are not calibrated between layers or models."))
    print(out,tabs["decision"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    save(**vars(p.parse_args()))
