"""V8. Frozen Qwen H16 directional co-variation, without any mask or partner image."""
from functools import lru_cache

import numpy as np

from .inc_fuse import require

CELLS = np.arange(576)
WINDOW = 6*(CELLS//96)+(CELLS%24)//4
GRID = np.arange(576).reshape(6,4,6,4).transpose(0,2,1,3).reshape(36,16)
SLOT = (CELLS//24)%4*4+CELLS%4
NAMES = tuple("sbulfeqwz")


@lru_cache(maxsize=1)
def rings():
    col,row = np.arange(36)%6,np.arange(36)//6
    dist = np.maximum(abs(row[:,None]-row),abs(col[:,None]-col))
    rotate = np.full((36,36),-1)
    for i in range(36):
        for d in range(1,6):
            ids, = np.where(dist[i]==d)
            if len(ids):
                require(len(ids)>1,"one-window distance")
                rotate[i,ids] = np.roll(ids,-(len(ids)//2))
    return dist,rotate


def unit(raw):
    require(raw.dtype==np.float64 and raw.ndim==3 and raw.shape[:2]==(576,4) and
            np.isfinite(raw).all(),"four H16 subrows")
    y = raw.mean(1)
    sizes = np.linalg.norm(y,axis=-1)
    require(sizes.min()>0,"empty H16 mean")
    return y/sizes[:,None]


def partners(r):
    """First closest cell per other window, then closest four. Global cell ascending breaks ties."""
    require(r.ndim==2 and r.shape[0]==576 and r.dtype==np.float64 and
            np.max(np.abs((r*r).sum(1)-1))<1.e-10,"unit cells")
    sim = r@r.T
    best = GRID[np.arange(36),np.argmax(sim[:,GRID],axis=2)]
    best.sort(axis=1)
    values = sim[CELLS[:,None],best]
    values[WINDOW[best]==WINDOW[:,None]] = -np.inf
    indices = np.argsort(-values,axis=1,kind="stable")[:,:4]
    chosen = best[CELLS[:,None],indices]
    require(np.isfinite(values[CELLS[:,None],indices]).all() and
            not (np.diff(np.sort(WINDOW[chosen],axis=1),axis=1)==0).any(),"distinct partners")
    return chosen


def controls(ids):
    require(ids.shape==(576,4) and ids.dtype.kind in "iu" and 0<=ids.min() and ids.max()<576 and
            (WINDOW[ids]!=WINDOW[:,None]).all() and (np.diff(np.sort(WINDOW[ids],axis=1),axis=1)!=0).all(),
            "outside partners")
    dist,rotate = rings()
    target = WINDOW[ids]
    other = rotate[WINDOW[:,None],target]
    require((target!=other).all() and (dist[WINDOW[:,None],target]==dist[WINDOW[:,None],other]).all() and
            (np.diff(np.sort(other,axis=1),axis=1)!=0).all(),"window-distance control")
    return GRID[target,15-SLOT[ids]],GRID[other,SLOT[ids]]


def norm(delta):
    return np.linalg.norm(delta,axis=1)


def score(x,ref,partners_ref):
    """Only this function makes the candidate. ref and its partner graph are from one healthy image."""
    d = x-ref
    h = d[partners_ref].mean(1)
    return norm(d-h),d,h


def analyze(query,ref,wrong):
    x,native = query
    r,nearest = ref
    w,shifted = wrong
    s,d,h = score(x,r,nearest)
    local,far = controls(nearest)
    baseline,size = norm(d),norm(h)
    global_mean = (d.sum(0)-d[GRID].sum(1)[WINDOW])/560.
    cross = np.einsum("ij,ij->i",d,h)
    energy = baseline**2+size**2
    require(np.allclose(s**2,energy-2*cross,rtol=1.e-11,atol=1.e-13),"alignment decomposition")
    z,_,_ = score(x,w,shifted)
    values = dict(s=s,b=baseline,u=norm(d-global_mean),l=norm(d-d[local].mean(1)),
                  f=norm(d-d[far].mean(1)),e=np.sqrt(energy),q=norm(d-d[native].mean(1)),
                  w=norm(d-d[shifted].mean(1)),z=z)
    require(tuple(values)==NAMES and all(v.shape==(576,) and np.isfinite(v).all() and
            0<=v.min()<=v.max()<=4.000001 for v in values.values()),"physical distances")
    def geometry(ids):
        dist = rings()[0]
        overlap = (ids[:,:,None]==nearest[:,None,:]).any(-1)
        return dict(similarity=np.einsum("id,ikd->ik",r,r[ids]).mean(1),
                    radius=dist[WINDOW[:,None],WINDOW[ids]].mean(1),agreement=overlap.mean(1))
    diagnostics = dict(norm=baseline,h_norm=size,dot=cross,
                       cosine=np.divide(cross,size*baseline,out=np.zeros_like(cross),where=size*baseline>0),
                       zero=(size*baseline==0).astype(float))
    for k,indices in (("s",nearest),("l",local),("f",far),("q",native),("w",shifted)):
        diagnostics.update({k+"_"+j:a for j,a in geometry(indices).items()})
    return values,diagnostics
