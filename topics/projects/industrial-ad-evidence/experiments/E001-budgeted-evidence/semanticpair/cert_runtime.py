"""C15c. Resolve the two distant peaks and, optionally, a thresholded heatmap."""
import numpy as np
import torch
import torch.nn.functional as F
from semanticpair.cert import MARGIN,N,SIZE,paired,readout

# Bank order is (merged cell, subpatch). The public layout is raster order.
ROWS={n:np.arange(n*n).reshape(n//2,n//2,2,2).transpose(0,2,1,3).reshape(-1) for n in (24,56)}
ROW=ROWS[N]
MODES=("median","p25","p50")
ARMS=tuple(a+"."+k for k in MODES for a in ("dense","exact"))+("exact.pair","alarm.p25","alarm.median")


def query(d):
    i,j=paired(d)
    v=d.ravel()
    return dict(positions=[int(i),int(j)],score=(float(v[i])+float(v[j]))/2)


def bound_needed(d,mode):
    second=float(d.ravel()[paired(d)[1]])
    if mode=="pair":
        return second
    if mode=="median":
        k=d.size//2-1
        return min(second,float(np.partition(d.ravel(),k)[k]))
    return min(second,float(d.max())*int(mode[1:])/100)


def run(bank,x,arm,cut,*,avoid128=True):
    kind,mode=arm.split(".")
    q=F.normalize(x.float().reshape(-1,384),dim=-1)
    n=round(len(q)**.5)
    size=n*n
    row=ROWS[n]
    limit=1792 if n==56 else 320
    if kind=="dense":
        d=bank.whole(q).cpu().numpy()[row].reshape(n,n)
        z=readout(d,mode,None)
        return z,[size],d,None
    u=bank.bound(q,4).cpu().numpy()[row].astype(float)+MARGIN
    idx=np.argsort(-u)
    f=np.full(size,-np.inf,dtype=np.float32)
    d=f.reshape(n,n)
    batches=[]
    target="pair" if kind=="alarm" else mode
    k=0
    stop=limit if target=="median" else 64
    while True:
        ix=idx[k:stop]
        ids=torch.from_numpy(row[ix]).to(q.device)
        # On this stack, 128 x 384 by 384 x 4608 changed FP32 rounding.
        # Count both real calls; no padding. Reproduce C15d-batches with avoid128=False.
        if avoid128 and n==24 and len(ix)==128:
            dx=torch.cat([bank.whole(q.index_select(0,part)) for part in ids.split(64)])
            f[ix]=dx.cpu().numpy()
            batches.extend((64,64))
        else:
            f[ix]=bank.whole(q.index_select(0,ids)).cpu().numpy()
            batches.append(len(ix))
        k=stop
        if k==size:
            if kind=="alarm" and query(d)["score"]<=cut:
                target="pair"
            else:
                target=mode
            break
        boundary=bound_needed(d,target)
        if u[idx[k]]<boundary:
            if kind=="alarm" and target=="pair" and query(d)["score"]>cut:
                target=mode
                if target=="median" and k<limit:
                    stop=limit
                    continue
                boundary=bound_needed(d,target)
                if u[idx[k]]<boundary:
                    break
            else:
                break
        # Upper ties included; only new rows are resolved. If the first peak
        # changes, the distant second can decrease. Re-check every round.
        end=int((u>=boundary).sum())
        stop=min(size,64*((end+63)//64)) if len(batches)<3 else size
        assert k<stop
    z=query(d) if target=="pair" else readout(d,target,None)
    return z,batches,d,u.reshape(n,n)
