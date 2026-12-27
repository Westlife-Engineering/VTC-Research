"""Shared geometry and fixed D26 objective. No evaluation masks."""
import csv
import numpy as np
from common import parent_file
from contrast.score import P
from centroidstudy.base import reload_data
from mapfusion.subpixel import move
from scorecard import read
from subpatch.features import quantize, ridge
from subpatch.service import local_features
from headscale.extract import PATHS, MAIN, source, KEYS


def labels(yx,ix,n):
    assert ix.shape==(len(yx),2)
    center=np.repeat(yx*n/1024,2,axis=0)
    dist=center-np.stack(np.divmod(ix.ravel(),n),-1)-.5
    return np.max(abs(dist),axis=1)<=1.5,dist.clip(-.5,.5)


def features(data):
    s,ix,v,t=data
    assert len(ix)==len(s) and v.shape==(len(s),2,9)
    z=(v.reshape(-1,9).astype(float)-s[:16].mean())/s[:16].std()
    return local_features("VH",z,None,t.reshape(-1,384).astype(float))


def headpos(ix,n,shift):
    return move(ix,n,quantize(shift.reshape(-1,2,2)))


def real(k,full,native,p):
    job,prefix=source(k,full,native)
    with np.load(parent_file(job,p+".npz")) as f:
        return tuple(f[prefix+t] for t in (*KEYS,"point"))


def olddata(fit):
    d=reload_data(fit)
    index=read(fit)["index"]
    assert len({b for j in index.values() for b in read(j)["bases"]})==96
    answer={}
    for p in P:
        old=d[p]
        meta=list(csv.DictReader(parent_file(index[p],"metadata.csv").open()))
        yx=np.asarray([[float(row[k]) for k in ("dy","dx")] for row in meta])
        base=np.repeat(np.array([int(row["base"]) for row in meta]),2)
        near,target=labels(yx,old["ix"],20)
        np.testing.assert_array_equal(near,old["z"]["near"])
        np.testing.assert_allclose(target,old["z"]["tag"],atol=1.e-12,rtol=0)
        x=np.hstack([old["x"][k] for k in "VH"])
        answer[p]=dict(old=dict(x=x,near=near,tag=old["z"]["tag"],yx=yx,base=base))
    return answer


def loadsets(fit,jobs):
    data=olddata(fit)
    assert {read(j)["product"] for j in jobs}==set(P)
    for job in jobs:
        cfg=read(job)
        p=cfg["product"]
        assert cfg["fit"]==fit and cfg["edits"]==960 and not cfg["probe"]
        assert cfg["old"]==read(fit)["index"][p]
        src=data[p]
        with np.load(parent_file(job,"observations.npz")) as f:
            for k,r in PATHS.items():
                vals=tuple(f[k+"."+key] for key in KEYS)
                ix=vals[1][16:]
                x=features(vals)[32:]
                near,tag=labels(src["old"]["yx"],ix,r.side//14)
                src[k]=dict(x=x,near=near,tag=tag,ix=ix,base=src["old"]["base"])
        common=np.logical_and.reduce([src[k]["near"] for k in MAIN])
        for k in MAIN:
            src[k]["common"]=common
    return data


def subset(key):
    return {"V":slice(0,384),"H":slice(384,406),"VH":slice(None)}[key]


def train(data,p,k,key="VH",mode="near",fold=None):
    xx=[];yy=[]
    assert mode in ("near","common") and fold in (None,0,1)
    for q in P:
        if q==p:
            continue
        src=data[q][k]
        use=src[mode].copy()
        if fold is not None:
            use&=src["base"]%2!=fold
        xx.append(src["x"][use,subset(key)])
        yy.append(src["tag"][use])
    x=np.concatenate(xx)
    y=np.concatenate(yy)
    assert x.shape==(len(y),{"V":384,"H":22,"VH":406}[key])
    return (*ridge(x,y),len(y))


def predict(x,model,key):
    w,b,_=model
    return x[:,subset(key)]@w+b
