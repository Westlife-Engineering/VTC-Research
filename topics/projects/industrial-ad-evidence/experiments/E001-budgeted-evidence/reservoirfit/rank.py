"""Symmetric rank insertion. The last item is the candidate. Smaller products win."""
from itertools import product
import numpy as np


def insert(train,x):
    # train [split, ref], x [split, query]. Maximal descending ranks for ties.
    rank=(train[:,:,None]>=train[:,None,:]).sum(1,dtype=np.int32)
    candidate=1+(train[:,None,:]>=x[:,:,None]).sum(2,dtype=np.int32)
    existing=rank[:,None,:]+(x[:,:,None]>=train[:,None,:])
    return candidate,existing


def combined(rank_x,other_x,rank_y,other_y):
    t=rank_x*rank_y
    rest=other_x*other_y
    upper=1+(rest<=t[:,:,None]).sum(2)
    lower=1+(rest<t[:,:,None]).sum(2)
    return upper,lower


def direct(pairs):
    ranks=(pairs[:,None]>=pairs[None,:]).sum(0)
    scores=ranks.prod(1)
    return (scores[:,None]<=scores[None,:]).sum(0)


def gate(fit,x):
    f,g=insert(fit[:,:,0],x)
    _,h=insert(fit[:,:,1],np.full_like(x,-np.inf,dtype=float))
    # Positive-limit observation is ranked 1 and increments every other rank.
    best=combined(f,g,np.ones_like(f),h+1)[0]
    worst=combined(f,g,np.full_like(f,fit.shape[1]+1),h)[0]
    return best,worst


def product_rank(fit,test):
    x,y=test[:,:,0],test[:,:,1]
    f,g=insert(fit[:,:,0],x)
    a,b=insert(fit[:,:,1],y)
    u,l=combined(f,g,a,b)
    best,worst=gate(fit,x)
    assert ((best<=u)&(u<=worst)).all()
    return dict(product=u,strict=l,low=f,high=a,best=best,worst=worst)


def standardized(fit,test):
    # All 65 contribute symmetrically to the per-view scale. Recompute per candidate.
    data=np.concatenate([np.broadcast_to(fit[:,None],(*test.shape[:2],*fit.shape[1:])),
                         test[:,:,None,:]],axis=2)
    norm=(data-data.mean(2,keepdims=True))/data.std(2,keepdims=True)
    assert np.isfinite(norm).all()
    x=norm[...,0];avg=.5*(x+norm[...,1])
    def rank(s):
        return (s>=s[:,:,-1:]).sum(2)
    return dict(zmean=rank(avg),zclip=rank(np.clip(avg,x-1.5,x+1.5)))


def verify():
    # Tied training rows and candidate, between-rank insertions and both limits.
    bounds=np.array([-2.,0.,.5,1.,2.])
    test=np.array(list(product(bounds,repeat=2)))
    patterns=np.array(list(product((0.,1.),repeat=6))).reshape(64,3,2)
    q=np.broadcast_to(test,(len(patterns),len(test),2))
    result=product_rank(patterns,q)
    for i,train in enumerate(patterns):
        grid=result["product"][i].reshape(5,5)
        assert (np.diff(grid,axis=1)<=0).all() and (np.diff(grid,axis=0)<=0).all()
        for j,row in enumerate(test):
            z=np.vstack([train,row])
            p=direct(z)
            assert p[-1]==result["product"][i,j]
            assert np.array_equal(p[::-1],direct(z[::-1]))
            for k in range(1,len(z)+1):
                assert (p<=k).sum()<=k
                assert (result["best"][i,j]<=k<result["worst"][i,j]) or (
                    (p[-1]<=k)==(result["worst"][i,j]<=k))
    return len(patterns)*len(test)
