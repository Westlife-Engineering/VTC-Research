"""Exact retained patch footprint by length weights on a one-axis integer shift."""
import numpy as np
from shiftphase.design import SHIFTS

def patch_set(ix):
    assert ix.shape[1]==1568
    a=np.zeros((len(ix),56*56),dtype=bool)
    np.put_along_axis(a,ix,True,1)
    assert a.sum()==len(ix)*1568
    return a.reshape(-1,56,56)

def recall(a,b,dy,dx,kind):
    assert not dy or not dx
    if dy:
        a,b=a.transpose(0,2,1),b.transpose(0,2,1)
    d=dx or dy
    x=np.arange(784)
    valid=(x>=28)&(x<756) if kind=="frame" else ((x+d>=0)&(x+d<784))
    x=x[valid]
    i,weight=np.unique((x//14)*56+(x+d)//14,return_counts=True)
    left=a[:,:,i//56]
    right=b[:,:,i%56]
    numer=(left&right).sum(1)@weight
    denom=left.sum(1)@weight
    assert np.all((numer<=denom)&(denom>0))
    return numer/denom

def overlap(f,p,tiny,pos):
    out=[]
    for j,(kind,dy,dx) in enumerate(SHIFTS):
        r=patch_set(f[f"{j}.support"])
        if not (dy or dx):
            original=r
            base=patch_set(f[f"{j}.base.kept"])[16:]
            continue
        rr=recall(original,r,dy,dx,kind)
        for label in ("Q","R","QR"):
            k=patch_set(f[f"{j}.{label}.kept"])[16:]
            a=recall(base,k,dy if "Q" in label else 0,dx if "Q" in label else 0,kind)
            out.append(dict(product=p,index=j,kind=kind,dy=dy,dx=dx,condition=label,
                            ref=1. if label=="Q" else rr.mean(),query=a.mean(),tiny=a[tiny].mean(),
                            normal=a[~pos].mean()))
    return out
