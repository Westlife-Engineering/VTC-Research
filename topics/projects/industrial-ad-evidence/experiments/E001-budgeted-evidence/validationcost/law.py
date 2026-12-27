"""DINO33b. Exact joint survival with paired cutoff donors, including ties."""
from math import comb
from itertools import combinations
import numpy as np

def ranklaw(a,n,r):
    """r-th largest among n drawn without replacement, including r=0 (+inf)."""
    if not r:
        return np.array([np.inf]),np.array([1.])
    L=len(a)
    assert 1<=r<=n<=L
    w=np.array([comb(i,r-1)*comb(L-i-1,n-r)/comb(L,n) for i in range(L)])
    assert abs(w.sum()-1)<1.e-12
    return np.sort(a)[::-1],w

def joint(a,b,n,r):
    """P(rth largest in A has descending rank i and B rank j in the full pool)."""
    if not r:
        return np.ones((1,1))
    L=len(a)
    assert a.shape==b.shape and 1<=r<=n<=L
    if n==L or np.array_equal(a,b):
        return np.diag(ranklaw(a,n,r)[1])
    # Ties resolved by the original order, which leaves threshold values unchanged.
    ra=np.argsort(-a,kind="stable").argsort()
    rb=np.argsort(-b,kind="stable").argsort()
    # First and second candidates must both be selected. Among remaining candidates
    # count four cells by whether each outranks the two selected cutoffs.
    x=ra[:,None]>ra
    y=rb[:,None]>rb
    above=x.astype(int)@y.astype(int).T
    selected=2-np.eye(L,dtype=int)
    na=ra[:,None]-x
    nb=rb[None,:]-y.T
    onlya=na-above
    onlyb=nb-above
    neither=L-selected-onlya-onlyb-above
    ix=np.arange(L+1)
    tab=np.array([[comb(i,j) for j in ix] for i in ix],float)
    def choose(total,left):
        assert total.min()>=0
        return np.where(left>=0,tab[total,left.clip(0)],0.)
    cnt=0.
    for common in range(r):
        da=r-1-x.astype(int)-common
        db=r-1-y.T.astype(int)-common
        cnt+=tab[above,common]*choose(onlya,da)*choose(onlyb,db)*choose(neither,n-selected-common-da-db)
    w=cnt[ra.argsort()][:,rb.argsort()]/comb(L,n)
    z=ranklaw(a,n,r)[1]
    for axis in (0,1):
        np.testing.assert_allclose(w.sum(axis),z,atol=1e-14,rtol=1e-13)
    return w

def verify():
    a=np.array([.1,.8,.8,.02,.2,.1,.4,.7,.91])
    b=np.array([.1,.5,.5,.68,.8,.93,.4,.7,.1])
    cases=0
    for n in range(1,10):
        for r in range(1,min(3,n)+1):
            ra=np.argsort(-a,kind="stable").argsort()
            rb=np.argsort(-b,kind="stable").argsort()
            w=np.zeros((9,9))
            for group in combinations(range(9),n):
                i,j=[np.sort(rank[list(group)])[r-1] for rank in (ra,rb)]
                w[i,j]+=1
            np.testing.assert_allclose(w/w.sum(),joint(a,b,n,r),rtol=0,atol=1e-14)
            cases+=1
    return cases

def plans(rest,common=False):
    # For the 8 vs 32 matched-support-control, both use donors outside that 32.
    if common:
        block=np.setdiff1d(np.arange(64),rest)[0]//32
        mask=rest//32!=block
        assert mask.sum()==32
        yield "same16",mask,16,1
        yield "same30",mask,30,2
        yield "same30c",mask,30,1
        return
    mask=np.ones(len(rest),bool)
    yield "T",mask,0,1
    for rule,n in (("R16",16),("R30",30),("full",len(rest))):
        for more in (0,1):
            k=(95*(n+more)+99)//100
            yield rule+("c" if more else ""),mask,n,n+1-k
