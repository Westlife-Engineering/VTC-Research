"""DINO43c. Exact expectation under two independently reassigned fixed-size budgets.

Work on the fixed development cohorts, with 56 disjoint potential normal
cutoff donors per product. The two route normalizations are trained on T16.
"""
from functools import lru_cache
from math import comb
import numpy as np


@lru_cache(2048)
def values(m,t,r):
    # d donor scores >= the focal score. Ties cannot pass.
    assert 1<=r<=t<=m
    return tuple(sum(comb(d,i)*comb(m-d,t-i) for i in range(r))/comb(m,t) for d in range(m+1))


@lru_cache(250000)
def integrate(m,k,t,r,both,only_low,only_high):
    """Assign k of m donors to the second route. Then draw t of m, keep r-th largest."""
    assert 0<=k<=m
    same=m-only_low-only_high
    assert both<=same
    chance=values(m,t,r)
    norm=comb(m,k)
    mass=0
    total=0.
    for x in range(min(only_low,k)+1):
        for y in range(max(0,k-x-same),min(only_high,k-x)+1):
            ways=comb(only_low,x)*comb(only_high,y)*comb(same,k-x-y)
            mass+=ways
            d=both+only_low-x+y
            total+=ways*chance[d]
    assert mass==norm
    return total/norm


def reroll(scores,donors,k,t,r):
    """Return the marginal strict alert probabilities for each possible focal score."""
    assert donors.ndim==2 and donors.shape[1]==2 and np.isfinite(donors).all() and np.isfinite(scores).all()
    a,b=(x[None,:]>=scores.reshape(-1,1) for x in donors.T)
    same=(a&b).sum(1)
    lost=(a&~b).sum(1)
    extra=(~a&b).sum(1)
    return np.asarray([integrate(len(donors),int(k),t,r,int(i),int(j),int(h))
               for i,j,h in zip(same,lost,extra,strict=True)]).reshape(scores.shape)
