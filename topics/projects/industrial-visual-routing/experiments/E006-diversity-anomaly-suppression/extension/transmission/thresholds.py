"""Exact step functions in a single threshold. Rows index (-inf,b0], (bi,b{i+1}], ..., (bm,inf)."""
import numpy as np
from common6 import require

NAMES=('micro_tp','fp','tp','auroc','ap','micro_at_05')


def nodes(events):
    require(events.ndim==2 and events.size and np.isfinite(events).all(),'invalid events')
    return np.r_[np.unique(events),np.inf]


def at(points,thresholds):
    return np.searchsorted(points,thresholds,side='left')


def batches(events,potential,points,size=128):
    n,k=events.shape
    require(n>0 and k in (1,3) and np.isfinite(events).all() and np.isfinite(potential).all()
            and potential.shape==(n,k+1) and (np.diff(points)>0).all() and points[-1]==np.inf,
            'invalid table')
    ids=np.arange(n)[None]
    for i in range(0,len(points),size):
        sl=slice(i,min(i+size,len(points)))
        levels=(events[None,:,:]>=points[sl,None,None]).sum(2,dtype=np.int32)
        yield sl,potential[ids,levels]


def calibrate(events,potential):
    grid=nodes(events)
    j=(95*len(events)+99)//100-1
    values=np.empty(len(grid))
    for sl,x in batches(events,potential,grid):
        values[sl]=np.partition(x,j,axis=1)[:,j]
    return np.column_stack((grid,values))


def metrics(x,cut,label):
    """Score ties are blocks. Label 0 is normal, 1 is micro, 2 is other positive."""
    rows,n=x.shape
    require(label.shape==(n,) and np.isin(label,[0,1,2]).all() and np.isfinite(x).all()
            and cut.shape==(rows,) and np.isfinite(cut).all(),'invalid readout')
    micro,neg,pos=label==1,label==0,label>0
    N,P=int(neg.sum()),int(pos.sum())
    require(N*P>0,'no ranking')
    alarm=x>cut[:,None]
    counts=[alarm[:,mask].sum(1) for mask in (micro,neg,pos)]
    # Sort once, then encode each row's blocks with a fresh local score index.
    idx=np.argsort(-x,axis=1,kind='stable')
    s=np.take_along_axis(x,idx,axis=1)
    start=np.column_stack((np.ones(rows,bool),s[:,1:]!=s[:,:-1]))
    group=(np.cumsum(start,axis=1)-1)+np.arange(rows)[:,None]*n
    def hist(mask):
        return np.bincount(group[mask[idx]],minlength=rows*n).reshape(rows,n)
    p,m,b=hist(pos),hist(micro),hist(neg)
    pc,mc,bc=[v.cumsum(axis=1) for v in (p,m,b)]
    auc=(p*(2*(N-bc)+b)).sum(1)/(2.*P*N)
    ap=(p*(pc/(pc+bc))).sum(1)/P
    key=(np.arange(rows),(bc>N//20).argmax(axis=1))
    require((b[key]>0).all(),'no false alarm boundary')
    interpolated=mc[key]-m[key]+(.05*N-(bc[key]-b[key]))/b[key]*m[key]
    result=np.column_stack((*counts,auc,ap,interpolated))
    require(np.isfinite(result).all(),'bad metrics')
    return result


def test(events,potential,label,calibration):
    require(calibration.ndim==2 and calibration.shape[1]==2 and calibration[-1,0]==np.inf
            and np.all(np.diff(calibration[:,0])>0) and np.isfinite(calibration[:,1]).all(),'invalid cuts')
    grid=np.union1d(calibration[:,0],nodes(events))
    values=np.empty((len(grid),len(NAMES)))
    cuts=calibration[at(calibration[:,0],grid),1]
    for sl,x in batches(events,potential,grid):
        values[sl]=metrics(x,cuts[sl],label)
    return np.column_stack((grid,values))


def pool(tables,micro):
    require(tables and micro>0 and all(v.shape[1]==len(NAMES)+1 and v[-1,0]==np.inf
            and (np.diff(v[:,0])>0).all() for v in tables),'product aggregation')
    grid=np.unique(np.concatenate([v[:,0] for v in tables]))
    pooled=sum(v[at(v[:,0],grid),1:] for v in tables)
    pooled[:,3:5]/=len(tables)
    pooled[:,5]/=micro
    require(np.isfinite(pooled).all() and (pooled>=0).all() and (pooled[:,3:]<=1.+1.e-12).all(),
            'invalid pooled metric')
    return np.column_stack((grid,pooled))


def ranges(grid,flags):
    require(grid.shape==flags.shape and flags.dtype==np.bool_ and (np.diff(grid)>0).all()
            and grid[-1]==np.inf,'bad range')
    starts=np.flatnonzero(flags&~np.r_[False,flags[:-1]])
    ends=np.flatnonzero(flags&~np.r_[flags[1:],False])
    for a,b in zip(starts,ends,strict=True):
        yield (-np.inf if a==0 else grid[a-1]),grid[b],int(a),int(b)
