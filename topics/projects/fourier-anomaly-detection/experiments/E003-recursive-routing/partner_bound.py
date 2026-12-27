"""Analytic pruning for the two-order-statistic no-mean gate. Only current upper bounds nominate rows."""
from __future__ import annotations
import numpy as np

T=1.255
GAP=1.e-10
ERR=2.**-11
MODES=("prefix","two","partners","two_then_partners")
CAPS=(2,4,8)
CELLS=576
MIDDLE=3*2304*1280*2
RETURN=3*4*1280*2
MAD_TO_SD=1.4826


def pair_value(x,y,mad):
    loc,spread=mad
    # PKB without the global background, in the historical floating-point order.
    raw=1.375*((x+y)*.5)+(-.375)*np.maximum(x,y)
    return ((raw-loc)/spread)/MAD_TO_SD


def value(x,mad):
    peaks=np.partition(x,-2)[-2:]
    return float(pair_value(peaks[-1],peaks[0],mad))


def partners(upper,mad):
    """Every unretained cell is certified unable to cross, even with its best legal partner."""
    assert upper.ndim==1 and upper.size>=2 and np.isfinite(upper).all()
    top=int(np.argmax(upper))
    partner=np.full_like(upper,upper[top])
    partner[top]=np.partition(upper,-2)[-2]
    score=pair_value(upper,partner,mad)
    assert np.isfinite(score).all() and score.shape==upper.shape
    eligible=np.flatnonzero(score>=T-GAP)
    assert len(eligible)!=1 and (len(eligible)==0 or top in eligible)
    return eligible


def certify(lo,hi,mad):
    l,r=value(lo,mad),value(hi,mad)
    assert np.isfinite((l,r)).all() and l<=r+GAP
    return "H" if l>T+GAP else "L" if r<T-GAP else "?"


def simulate(lower,upper,precise_lo,precise_hi,mad,mode):
    # Do not inspect any precise field before fixing the requested indices.
    assert mode in MODES
    lo=lower.copy();hi=upper.copy()
    done=np.zeros_like(lo,dtype=bool)
    verdict=certify(lo,hi,mad)
    if mode=="prefix":
        return ("L" if verdict=="L" else "?"),0,0
    count=last=0
    if verdict=="?" and mode in ("two","two_then_partners"):
        cells=np.argsort(-hi,kind="stable")[:2]
        done[cells]=True
        lo[cells]=precise_lo[cells];hi[cells]=precise_hi[cells]
        count=2
        verdict=certify(lo,hi,mad)
    if verdict=="?" and mode in ("partners","two_then_partners"):
        candidates=partners(hi,mad)
        cells=candidates[~done[candidates]]
        lo[cells]=precise_lo[cells];hi[cells]=precise_hi[cells]
        last=len(cells)
        verdict=certify(lo,hi,mad)
    return verdict,count,last


def intervals(merger,pre,post,layer,err):
    assert pre.shape==post.shape==(3,CELLS,4)
    assert merger.shape==(CELLS,) and pre.dtype==post.dtype==merger.dtype==np.float32
    out=np.zeros((4,4,CELLS),dtype=np.float64)
    out[:,0]=merger
    def dist(sim):
        return (np.float32(1)-np.clip(sim,-1.,1.).astype(np.float32)).max(axis=-1)
    out[1,1:]=dist(pre)
    if err:
        out[2,1:]=dist(np.maximum(pre,post.astype(np.float64)+err))
        out[3,1:]=dist(np.maximum(pre,post.astype(np.float64)-err))
    else:
        out[2,1:]=out[3,1:]=dist(np.maximum(pre,post))
    loc,scale=layer
    z=((out-loc)/scale).mean(1)
    assert z.shape==(4,CELLS)
    assert (z[0]<=z[2]).all() and (z[2]<=z[3]).all() and (z[3]<=z[1]).all()
    return z


def costs(n,cap,decision):
    verdict,k,j=decision
    assert 0<cap<n and 0<=k+j<=CELLS and verdict in ("L","H","?")
    checks=(k>0)+(j>0)
    fallback=int(verdict=="?")
    entered=int(bool(checks) or fallback)
    bytes_full=n*MIDDLE
    units=cap*CELLS+(n-cap)*(k+j+CELLS*fallback)
    return dict(images=1,prefix_exit=int(not entered),checks=checks,queries=k+j,
                fallback=fallback,round_two=int(checks==2),full_bytes=bytes_full,
                query_bytes=(k+j)*RETURN,host_scan_min=(n-cap)*MIDDLE*checks,
                host_upload=(cap+fallback*(n-cap))*MIDDLE,
                gpu_upload=(cap+entered*(n-cap))*MIDDLE,
                pairs=units*3*4*2304,full_pairs=n*CELLS*3*4*2304)
