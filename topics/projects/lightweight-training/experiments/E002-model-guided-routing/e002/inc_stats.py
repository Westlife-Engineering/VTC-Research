"""Paired cluster bootstrap with leave-product-out normal quantiles refitted on every draw.

All appearances of the target product are removed together from calibration. Multiple copies
of other products carry their corresponding multiplicity. Observations inside a product stay
together, including both members of each pair. Fixed-parent thresholds are reported separately.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np
from .config import digest
from .inc_parent import auc,emit
from .inc_score import folds
from .runlog import write_json

METRICS = ("D","C","rank","both_binary","N_binary","V_binary","V_type","N_type","V_location","N_location",
           "V_joint","N_joint","type_rank1","location_rank1","type_beats_normal","location_beats_normal",
           "type_E","location_E","N_type_gate","V_type_gate","N_location_gate","V_location_gate","coverage")


def read(path, allowed=()):
    result = defaultdict(dict)
    with Path(path).open(newline="") as f:
        for row in csv.DictReader(f):
            a = row["arm"]
            if allowed and a not in allowed:
                continue
            pid=row["pair_id"]
            if pid in result[a]:
                raise ValueError("duplicate case")
            result[a][pid]=row
    return dict(result)


def bootstrap(k,draws,seed):
    if k<2:
        raise ValueError("need at least two distinct products")
    generator=np.random.default_rng(seed)
    weights=generator.multinomial(k,np.ones(k)/k,size=draws)
    while (bad:=(weights>0).sum(axis=1)<2).any():
        weights[bad]=generator.multinomial(k,np.ones(k)/k,size=int(bad.sum()))
    return np.concatenate([np.ones((1,k),dtype=np.int64),weights])


def refit(v,n,g,weights,alphas=(10,5)):
    """Entry zero uses the original products once each."""
    draws,k=weights.shape
    output={prefix+str(target):np.zeros(draws) for target in alphas for prefix in ("hit","fp")}
    sizes=np.bincount(g,minlength=k)
    if np.any(sizes==0):
        raise ValueError("absent cluster")
    den=weights@sizes
    for idx in range(k):
        held=g==idx
        remaining=np.flatnonzero(~held)
        ordered=remaining[np.argsort(-n[remaining],kind="stable")]
        counts=np.cumsum(weights[:,g[ordered]],axis=1,dtype=np.int32)
        assert np.all(counts[:,-1]>0)
        for target in alphas:
            # Use an integer count to avoid floating-point cutoff differences.
            cut_at=counts[:,-1]*target//100
            threshold=n[ordered[(counts>cut_at[:,None]).argmax(axis=1)]]
            for prefix,x in (("hit",v),("fp",n)):
                alarm=(x[held][None,:]>threshold[:,None]).sum(1)
                output[prefix+str(target)]+=weights[:,idx]*alarm
    return {key:z/den for key,z in output.items()}


def weighted(x,g,w):
    usable=np.isfinite(x)
    totals=np.bincount(g[usable],weights=x[usable],minlength=w.shape[1])
    den=w@np.bincount(g[usable],minlength=w.shape[1])
    return np.divide(w@totals,den,out=np.full(len(w),np.nan),where=den>0)


def results(by_pid, pids, g, weights, parent=None, batches=None):
    rows=[by_pid[k] for k in pids]
    read_float=lambda key: np.asarray([float(z.get(key) or "nan") for z in rows])
    v,n=read_float("v"),read_float("n")
    if not (np.isfinite(v).all() and np.isfinite(n).all()):
        raise ValueError("missing binary answers")
    draws,k=weights.shape
    out,group,scales={}, {}, {}
    def add(key,x):
        if np.isfinite(x).any():
            out[key]=weighted(x,g,weights)
            group[key]=weighted(x,g,np.eye(k))
            scales[key]=int(np.isfinite(x).sum())
    for key in METRICS:
        add(key,read_float(key))
    if "N_binary_pred" in rows[0]:
        for name,col in (("hits","V_binary_pred"),("fp","N_binary_pred")):
            add(name,np.array([float(q[col]=="Yes") for q in rows]))
    wh=np.asarray([auc(v[g==a],n[g==a]) for a in range(k)])
    out["within_auc"]=weights@wh/k
    group["within_auc"]=wh
    scales["within_auc"]=len(pids)
    # Each product pair contributes blockwise comparisons with ties split equally.
    grid=np.asarray([[auc(v[g==a],n[g==b]) for b in range(k)] for a in range(k)])
    sizes=np.bincount(g,minlength=k)
    mix=weights*sizes
    out["auc"]=np.sum((mix@grid)*mix,axis=1)/(mix.sum(1)**2)
    scales["auc"]=len(pids)
    boot=refit(v,n,g,weights)
    for key,x in boot.items():
        direct=read_float(key)
        if not np.isclose(direct.mean(),x[0]):
            raise ValueError("fold mismatch "+key)
        add(key,direct)
        out[key]=x
    cameras=np.array([x["camera"] for x in rows])
    wcam=np.array([np.mean([auc(v[(g==i)&(cameras==c)],n[(g==i)&(cameras==c)])
                            for c in sorted(set(cameras[g==i]))]) for i in range(k)])
    out["camera_auc"]=weights@wcam/k
    group["camera_auc"]=wcam
    scales["camera_auc"]=len(pids)
    if batches:
        batch=np.array([batches[pid] for pid in pids])
        pooled={key:np.zeros(len(weights)) for key in boot}
        within=np.zeros(k)
        decisions={key:np.zeros(len(g)) for key in boot}
        for label in sorted(set(batch)):
            where=batch==label
            size=np.bincount(g[where],minlength=k)
            if not np.all(size==size[0]) or not size[0]:
                raise ValueError("need a complete sample balanced across products in each batch")
            within+=np.asarray([auc(v[where&(g==j)],n[where&(g==j)]) for j in range(k)])*where.mean()
            for key,x in refit(v[where],n[where],g[where],weights).items():
                pooled[key]+=x*where.mean()
            for target in (10,5):
                hit,fp,_=folds(v[where],n[where],g[where],target/100.)
                decisions["hit"+str(target)][where]=hit
                decisions["fp"+str(target)][where]=fp
        for key,x in pooled.items():
            assert np.isclose(decisions[key].mean(),x[0])
            add("batch_"+key,decisions[key])
            out["batch_"+key]=x
        out["batch_within_auc"]=weights@within/k
        group["batch_within_auc"]=within
        scales["batch_within_auc"]=len(g)
    if parent:
        if set(parent) & set(pids):
            raise ValueError("threshold donor query overlaps target")
        for target in (10,5):
            tables=defaultdict(set)
            for z in parent.values():
                tables[z["product"]].add(float(z["t"+str(target)]))
            if any(len(values)!=1 for values in tables.values()):
                raise ValueError("multiple fold thresholds")
            threshold=np.array([next(iter(tables[z["product"]])) for z in rows])
            add(f"frozen_hit{target}",(v>threshold).astype(float))
            add(f"frozen_fp{target}",(n>threshold).astype(float))
    return out,group,scales

def estimate(data,refs,draws,seed,parent=None,batches=None):
    first=next(iter(data.values()))
    pids=sorted(first)
    products,g=np.unique([first[pid]["product"] for pid in pids],return_inverse=True)
    w=bootstrap(len(products),draws,seed)
    all_arms={}
    for a,by in data.items():
        if set(by)!=set(pids) or any(by[k]["product"]!=first[k]["product"] for k in pids):
            raise ValueError("cohort mismatch")
        all_arms[a]=results(by,pids,g,w,None if parent is None else parent.get(a.removesuffix('.r2')),batches)
    records=[]
    for a,(alt,ag,ad) in all_arms.items():
        for b in ["",*refs]:
            if a==b:
                continue
            base,bg,bd=all_arms[b] if b else ({},{},{})
            for key,row in alt.items():
                if b and key not in base:
                    continue
                if b and ad[key]!=bd[key]:
                    raise ValueError(f"denominators differ for {key}")
                delta=row-base.get(key,0.)
                lo,hi=np.nanquantile(delta[1:],[.025,.975])
                rec=dict(arm=a,reference=b,metric=key,n=ad[key],value=float(row[0]),
                         contrast=float(delta[0]),lo=float(lo),hi=float(hi),draws=int(np.isfinite(delta[1:]).sum()))
                if key in ag and b:
                    dif=ag[key]-bg[key]
                    rec.update(products_higher=int(np.sum(dif>1.e-12)),products_lower=int(np.sum(dif< -1.e-12)))
                records.append(rec)
    return records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases",required=True,type=Path)
    p.add_argument("--parent",type=Path)
    p.add_argument("--split-ids",type=Path,nargs="*",default=[])
    p.add_argument("--refs",required=True,nargs="+")
    p.add_argument("--arms",nargs="*",default=[])
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--draws",type=int,default=4000)
    a=p.parse_args()
    selected=read(a.cases,a.arms)
    source=read(a.parent,[name.removesuffix(".r2") for name in a.arms]) if a.parent else None
    batches={}
    for index,path in enumerate(a.split_ids):
        for pid in json.loads(path.read_bytes()):
            if pid in batches:
                raise ValueError("overlapping batches")
            batches[pid]=index
    if batches and set(batches)!=set(next(iter(selected.values()))):
        raise ValueError("batch union mismatch")
    if (a.arms and set(a.arms)!=set(selected)) or not set(a.refs)<=set(selected) or a.out.suffix!=".csv":
        raise ValueError("invalid selection")
    table=estimate(selected,a.refs,a.draws,a.seed,source,batches)
    emit(a.out,table)
    write_json(a.out.with_suffix(".json"),dict(method="cluster bootstrap by product, shared resamples, refit thresholds",
        split_ids={str(f):digest(f) for f in a.split_ids},
        frozen="untouched parent folds (fixed during resampling)" if source else None,
        cases=digest(a.cases),parent=digest(a.parent) if a.parent else None,
        refs=a.refs,arms=list(selected),draws=a.draws,seed=a.seed,scorer=digest(__file__),table=digest(a.out)))
    print(len(selected),"arms",len(table),"estimates",a.draws,"paired draws")


if __name__=="__main__":
    main()
