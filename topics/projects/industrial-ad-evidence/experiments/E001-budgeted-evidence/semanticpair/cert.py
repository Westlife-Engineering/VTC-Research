"""C15. Certify a complete thresholded mass map from subset upper bounds."""
import numpy as np
from semanticpair.area import shapes
from semanticpair.dino_box import anchor,paired

BASE=("median","fit","p25","p50","p75","p90")
SIDE=100
MARGIN=.0002
N=56
SIZE=N*N


def floor_value(d,mode,fit):
    if mode=="median":
        # Two central order statistics of the original 56x56 grid.
        return float(np.median(d.astype(float)))
    if mode=="fit":
        return fit
    return float(d.max())*int(mode[1:])/100


def unsigned(z):
    # Same candidate arithmetic, origin order and ties as C14 AD.
    best=-np.inf
    for h,w in shapes(SIDE):
        y,u=anchor(len(z),h)
        x,v=anchor(len(z),w)
        b=u@z@v.T
        i,j=divmod(int(b.argmax()),len(x))
        if b[i,j]>best:
            best=b[i,j]
            box=[int(y[i]),int(x[j]),int(y[i])+h,int(x[j])+w]
    return box,float(best)


def readout(d,mode,fit):
    a,b=paired(d)
    v=d.ravel()
    tau=floor_value(d,mode,fit)
    z=np.maximum(d.astype(float)-tau,0.)**2
    rect,total=unsigned(z)
    return dict(positions=[int(a),int(b)],score=(float(v[a])+float(v[b]))/2,
                tau=tau,total=total,rect=rect)


def necessary_threshold(d,mode,value):
    second=float(d.ravel()[value["positions"][1]])
    target=value["tau"]
    if mode=="median":
        k=d.size//2-1
        target=float(np.partition(d.ravel(),k)[k])
    return min(target,second)


def oracle(d,u,mode,fit):
    # Idealized number of probes in descending upper-bound order.
    assert d.shape==u.shape==(N,N) and (d<=u).all() and d.min()>-MARGIN
    full=readout(d,mode,fit)
    sel=u>=necessary_threshold(d,mode,full)
    test=readout(np.where(sel,d,np.float32(-MARGIN)),mode,fit)
    assert test==full
    return dict(**full,need=int(sel.sum()))
