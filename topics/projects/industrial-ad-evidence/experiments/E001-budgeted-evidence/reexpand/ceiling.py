"""Exact negative short circuit and shuffled upper-score controls."""
from functools import lru_cache
from math import comb
import numpy as np
from reexpand.cutoffs import values
from validationcost.law import ranklaw


def ceiling(s,k):
    # Top k *different* 2x2 cells. Sort stably as in B3 routing, reduce in binary64.
    if k not in (1,2) or s.ndim!=2 or s.shape[1]!=784 or not np.isfinite(s).all():
        raise ValueError("B3 scores")
    return np.sort(s,axis=1)[:,-k:].astype(float).mean(1)


def evaluate(cap,score,cuts):
    if not all(np.isfinite(v).all() for v in (score,cap,cuts)):
        raise ValueError("non-finite")
    if score.shape!=cap.shape or score.ndim!=1 or cuts.ndim!=1:
        raise ValueError("shape")
    run=cap[:,None]>cuts
    alarms=run&(score[:,None]>cuts)
    if not np.array_equal(alarms,np.minimum(score,cap)[:,None]>cuts):
        raise ValueError("non-equivalence")
    return run,alarms


@lru_cache(32)
def kernel(m,n,r):
    # For A scores and B caps >= threshold, a uniformly permuted pairing has
    # hypergeometric intersection. Among n calibration draws, at most r-1
    # intersecting members may appear for the threshold to exceed the cutoff.
    w=np.array(values(m,n,r))
    prob=np.empty((m+1,m+1))
    for a in range(m+1):
        for b in range(a+1):
            ways=[comb(a,j)*comb(m-a,b-j) for j in range(b+1)]
            assert sum(ways)==comb(m,b)
            prob[a,b]=prob[b,a]=sum(w[j]*p for j,p in enumerate(ways))/comb(m,b)
    prob.flags.writeable=False
    return prob


def shuffled(cap,score,c,d,n=30,r=2):
    """Queries and calibration samples each shuffle their B3 score within product."""
    assert cap.ndim==score.ndim==c.ndim==d.ndim==1 and cap.shape==score.shape and c.shape==d.shape
    vals=np.unique(np.r_[cap,score])
    lookup=kernel(len(c),n,r)[(c>=vals[:,None]).sum(1),(d>=vals[:,None]).sum(1)]
    idx=np.searchsorted(vals,cap)
    table=np.minimum(idx[None,:],np.searchsorted(vals,score)[:,None])
    # Jointly shuffled, queries only and calibration only. Keep ties strict.
    focus=lookup[table].mean(1)
    time=lookup[idx]
    f,p=ranklaw(np.minimum(c,d),n,r)
    direct=((score[:,None]>f)*(cap[:,None]>f).mean(0))@p
    donor=lookup[np.minimum(idx,np.searchsorted(vals,score))]
    return dict(both=focus,query=direct,donor=donor,shuffled_calls=time)
