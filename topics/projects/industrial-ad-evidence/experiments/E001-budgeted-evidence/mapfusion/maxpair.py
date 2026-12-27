"""Exact maximum sum of a separated pair on an n by n patch lattice."""
from functools import lru_cache
import numpy as np
from peakspace.peaks import Peak,get,distance,coords


@lru_cache(maxsize=64)
def prefix(n,r):
    """At most M patches in the closed disk about any one patch.

    At least one of the top M+1 sites is feasible with the top site.
    Pairs using a site after rank M+1 cannot beat that two-site value.
    Equal-valued solutions prefer the earliest feasible pair in stable
    score order, which also belongs to the prefix.
    """
    y,x=coords(n)
    size=int(np.sum(((y-n//2)**2+(x-n//2)**2)*1024**2<=(n*r)**2))
    assert 1<=size<n*n
    # For complete interior disks the middle-site count is the lattice
    # bound. The maximum is also central if clipped by opposite edges.
    return size+1


def optimize(d,n,r):
    assert d.ndim==2 and d.shape[1]==n*n
    k=prefix(n,r)
    order=np.argsort(-d,axis=1,kind="stable")[:,:k]
    a,b=np.triu_indices(k,1)
    y,x=np.divmod(order,n)
    keep=((y[:,a]-y[:,b])**2+(x[:,a]-x[:,b])**2)*1024**2>(r*n)**2
    best=get(d,order).astype(float)
    assert np.isfinite(best[:,-1]).all()
    val=np.where(keep,best[:,a]+best[:,b],-np.inf)
    j=np.argmax(val,axis=1)
    ix=get(order,np.stack([a[j],b[j]],axis=1))
    score=get(d,ix).astype(float).mean(1)
    assert (distance(ix,n)>r).all() and np.array_equal(score,val.max(1)/2)
    return Peak(score,ix,get(d,ix)[:,1],None,n*n)


def upper_pair(d,n,r):
    """Exact upper sum after restoring bounds on all unresolved distances."""
    return optimize(d,n,r).score
