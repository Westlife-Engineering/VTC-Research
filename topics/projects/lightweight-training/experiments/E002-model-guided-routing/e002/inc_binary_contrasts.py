"""Shared E002 binary intervention contrasts on the two added X batches.

Use the accepted F7 fitting rule, holding out *all copies* of each product
on every draw. Subsets are taken after fitting the 17-product threshold.
No row with a missing question may be counted as an observed failure.
"""
import csv
from itertools import product
import json

import numpy as np

from .inc_cascade import X_MANIFEST
from .inc_cycle_stats import ROLES, auc, calibrate
from .inc_fuse import read, require, sha
from .inc_fuse_stats import METRICS, bootstrap, decisions

DRAWS = 4000
SEED = 42


def source(root,name,proof):
    p=root/"summary"/name
    meta=json.loads(read(p/"audit.json",proof))
    raw=read(p/"cases.csv",proof)
    require(meta.get("manifest")==X_MANIFEST and meta["sha"]["cases.csv"]==sha(raw),name+" proof")
    return list(csv.DictReader(raw.decode().splitlines())),meta


class Design:
    def __init__(self,pairs,draws=DRAWS):
        self.pairs=pairs
        self.ids=ids=sorted(pairs)
        def meta(key):
            return np.array([pairs[i][key] for i in ids])
        self.products,self.group=np.unique(meta("product"),return_inverse=True)
        self.camera=meta("camera")
        self.batch=meta("batch")
        self.weights=bootstrap(len(self.products),draws,SEED)
        self.w=self.weights[:,self.group]
        self.subgroups=dict(tiny=meta("bin")=="tiny",large=meta("bin")!="tiny",
                            QS=meta("code")=="QS",other=meta("code")!="QS")
        self.joint=[np.flatnonzero(self.group==j) for j in range(len(self.products))]
        require(len(ids)==360 and len(self.products)==18 and all(len(ix)==20 for ix in self.joint),"X sizes")
        require(all(len(set(self.camera[ix]))==5 and len(set(self.batch[ix]))==2 for ix in self.joint),"X layout")

    def mean(self,values,subset=None):
        # A row of values is either one observed vector, or one refit per draw.
        w=self.w if subset is None else self.w[:,subset]
        v=values if subset is None else values[...,subset]
        require(np.isfinite(v).all() and v.shape in (w.shape,(w.shape[1],)),"outcome")
        den=w.sum(1)
        num=np.einsum("dn,n->d",w,v) if v.ndim==1 else np.einsum("dn,dn->d",w,v)
        return np.divide(num,den,out=np.full(len(w),np.nan),where=den>0)

    def gate(self,active,source,method,fixed):
        require(active.shape==source.shape==(len(self.ids),2,2),"score shape")
        if method=="g16":
            active,source=active[...,::-1],source[...,::-1]
            method="m"
        rows,folds,_=calibrate(self.ids,self.products,self.group,self.batch,active,source,method,True,
                               self.weights[:1])
        if fixed:
            return rows,list(folds),{k:np.array([int(z[k]) for z in rows]) for k in METRICS},None
        by={(t["batch"],t["product"]):t for t in folds}
        flags,ok=decisions(rows,by,self.group,self.weights,"m" if method=="m" else "z","batch")
        return rows,list(by.values()),dict(zip(METRICS,np.moveaxis(flags,-1,0),strict=True)),ok


def observed(rows,name,dtype=float):
    return np.array([[z[name] for z in pair] for pair in rows],dtype=dtype)


def auc_products(design,score,axis=None):
    out=[]
    for ix in design.joint:
        if axis is None:
            out.append(auc(score[ix]))
        else:
            out.append(np.mean([auc(score[ix[axis[ix]==c]]) for c in sorted(set(axis[ix]))]))
    return np.array(out)


def estimate(design,rows,orig,methods,subsets,extra,tables,context,check=None):
    """Return resampled means, observed flags and per-product outcomes."""
    m=observed(rows,"m")
    g=observed(rows,"g16") if "g16" in rows[0][0] else np.zeros_like(m)
    require(np.isfinite(m).all() and np.isfinite(g).all(),"finite")
    values=np.stack((m,g),axis=-1)
    if orig is None:
        orig=values
    stats={}
    block={}
    point={}
    flags={}
    sizes={}
    select=dict(design.subgroups)
    select.update(subsets)
    def add(name,x,*,flag=False,sub=False,valid=None):
        require(name not in stats,"duplicate metric")
        stat=design.mean(x)
        if valid is not None:
            stat[~valid]=np.nan
        stats[name]=stat
        sizes[name]=len(m)
        if sub:
            for key,clip in select.items():
                if not clip.any():
                    continue
                v=design.mean(x,clip)
                if valid is not None:
                    v[~valid]=np.nan
                stats[key+"__"+name]=v
                sizes[key+"__"+name]=int(clip.sum())
        y=x if x.ndim==1 else x[0]
        point[name]=y
        if flag:
            flags[name]=y
        block[name]=np.array([y[ix].mean() for ix in design.joint])
    v,n=m.T
    add("D",v-n,sub=True)
    add("C",(v+n)/2)
    add("V_m",v)
    add("N_m",n)
    add("rank",v>n,flag=True)
    add("pair_tie",v==n,flag=True)
    for i,t in enumerate(("V_","N_")):
        for key in ("yes","invalid","tie"):
            add(t+key,observed(rows,key,int)[:,i],flag=True,sub=key=="yes")
    for k,x in extra.items():
        add(k,np.asarray(x,float),sub=True)
    for axis,col in (("within_auc",None),("camera_auc",design.camera),("batch_within_auc",design.batch)):
        block[axis]=auc_products(design,m,col)
        stats[axis]=design.weights @ block[axis]/len(design.products)
        sizes[axis]=len(m)
    for method,fixed in product(methods,(False,True)):
        recs,folds,events,ok=design.gate(values,orig if fixed else values,method,fixed)
        if check is not None:
            check(method,recs)
        policy="fixed" if fixed else "batch"
        prefix=policy+"_"+method+"_"
        tables["folds"].extend(dict(**context,method=method,policy=policy,**r) for r in folds)
        for key in ("v","n","t10","t5"):
            point[prefix+key]=np.array([z[key] for z in recs])
        for key,x in events.items():
            add(prefix+key,x,flag=True,sub=key.endswith("10"),valid=ok)
    for i,pid in enumerate(design.ids):
        tables["cases"].append(dict(**context,pair_id=pid,product=design.products[design.group[i]],
            batch=design.batch[i],camera=design.camera[i],**{k:x[i] for k,x in point.items()}))
    for j,label in enumerate(design.products):
        nitem=len(design.joint[j])
        tables["product"].append(dict(**context,product=label,n=nitem,**{
            k:int(round(x[j]*nitem)) if k in flags else x[j] for k,x in block.items()}))
    tables["main"].append(dict(**context,n=len(m),**{k:int(y.sum()) for k,y in flags.items()},
        **{k:stats[k][0] for k in block if k not in flags}))
    return values,stats,flags,sizes


def ci(x):
    y=x[1:][np.isfinite(x[1:])]
    require(len(y)>0 and np.isfinite(x[0]),"insufficient draws")
    lo,hi=np.quantile(y,[.025,.975])
    return dict(contrast=x[0],lo=lo,hi=hi,draws=len(y))


def contrast(tables,context,estimates,coeff):
    keys=list(coeff)
    _,first,_,sizes=estimates[keys[0]]
    require(all(sizes==estimates[k][3] for k in keys),"different sample masks")
    for metric in first:
        left=sum(v*estimates[k][1][metric] for k,v in coeff.items() if v>0)
        right=sum(-v*estimates[k][1][metric] for k,v in coeff.items() if v<0)
        kind="strata" if "__" in metric else "paired"
        tables[kind].append(dict(**context,metric=metric,n=sizes[metric],value=left[0],reference_value=right[0],
                                 **ci(left-right)))
    if len(coeff)==2 and list(coeff.values())==[1,-1]:
        before,after=estimates[keys[1]][2],estimates[keys[0]][2]
        for metric,a in after.items():
            b=before[metric]
            tables["flips"].append(dict(**context,metric=metric,n=len(a),before=int(b.sum()),after=int(a.sum()),
                                        added=int((a>b).sum()),lost=int((a<b).sum())))
