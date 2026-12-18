"""Finite-population expectation for a binary switch with a recalibrated normal cutoff."""
import functools
import math
import numpy as np
from common6 import require


@functools.lru_cache(maxsize=50000)
def choose(n,h):
    return math.comb(n,h) if 0<=h<=n else 0


@functools.lru_cache(maxsize=400000)
def probability(n,h,p,q,u):
    """P(high-only bad assigned high + low-only bad assigned low <= u)."""
    require(0<=h<=n and min(p,q)>=0 and p+q<=n,'invalid population')
    if u<0:
        return 0.
    if u>=p+q:
        return 1.
    if max(0,h-n+p)+max(0,q-h)>u:
        return 0.
    if min(p,h)+min(q,n-h)<=u:
        return 1.
    total=0
    for i in range(max(0,h-n+p),min(h,p,u)+1):
        first=choose(p,i)
        for j in range(max(0,q-h+i),min(q,u-i,n-h)+1):
            total+=first*choose(q,j)*choose(n-p-q,h-i-q+j)
    denom=choose(n,h)
    require(0<=total<=denom,'impossible cdf')
    return total/denom


def cut_law(answers,high,eligible):
    """Every possible cutoff comes from an observed normal score. Accumulate exact CDF."""
    N=len(answers)
    require(answers.shape==(N,2) and np.isfinite(answers).all() and eligible.shape==high.shape==(N,)
            and eligible.dtype==high.dtype==np.bool_ and N>0,'normal variables')
    data=answers[eligible]
    n=len(data)
    h=int(high[eligible].sum())
    held=answers[~eligible,high[~eligible].astype(int)]
    support=np.union1d(np.unique(data),held)
    tail=N-(95*N+99)//100
    def counts(x):
        return np.searchsorted(np.sort(x),support,side='right')
    # Scores strictly above the trial cutoff count against the permitted upper tail.
    both=n-counts(data.min(1))
    p=n-counts(data[:,1])-both
    q=n-counts(data[:,0])-both
    u=tail-both-(len(held)-counts(held))
    unknown=np.flatnonzero((u>=0)&(u<p+q))
    cdf=(u>=p+q).astype(float)
    for i in unknown:
        cdf[i]=probability(n,h,int(p[i]),int(q[i]),int(u[i]))
    require((np.diff(cdf)>=0).all() and cdf[-1]==1.,'invalid cutoff law')
    keep=np.r_[cdf[0]>0.,np.diff(cdf)>0.]
    return np.column_stack((support[keep],cdf[keep]))


def alarm(law,scores):
    """P(cutoff < test score), preserving strict ties."""
    require(len(law)>0 and law[-1,1]==1. and np.all(np.diff(law[:,0])>0)
            and np.all(np.diff(law[:,1])>0),'invalid trigger distribution')
    return np.r_[0.,law[:,1]][np.searchsorted(law[:,0],scores,side='left')]


def pair_rates(data,labels):
    """Entry (i,j) compares endpoint i on a positive image with j on a normal image."""
    pos=labels>0
    require(pos.any() and not pos.all(),'two classes')
    ps=data[pos]
    normal=data[~pos]
    rates=np.empty((2,2))
    for j in range(2):
        v=np.sort(normal[:,j])
        rates[:,j]=(np.searchsorted(v,ps,'left')+np.searchsorted(v,ps,'right')).mean(0)/(2.*len(v))
    return rates


def expected_auc(rates,n,h):
    require(n>=2 and 0<=h<=n,'binary test design')
    k=n-h
    counts=np.array([[k*(k-1),k*h],[h*k,h*(h-1)]])
    require(counts.sum()==n*(n-1),'pair mass')
    return float((counts*rates).sum()/(n*(n-1)))


def expectation(law,data,labels,h):
    n=len(data)
    require(labels.shape==(n,) and np.isin(labels,[0,1,2]).all() and np.isfinite(data).all(),
            'invalid test panel')
    response=alarm(law,data)
    prob=(response[:,0]*(n-h)+response[:,1]*h)/n
    return np.array([prob[labels==1].sum(),prob[labels==0].sum(),prob[labels>0].sum(),
                     expected_auc(pair_rates(data,labels),n,h)])


def fixed(cuts,data,y):
    flags=data>cuts[None,:]
    return np.column_stack([flags[y==1].sum(0),flags[y==0].sum(0),flags[y>0].sum(0),
                         pair_rates(data,y).diagonal()])


def shifts(points,means,hosts,ap,gates):
    v=points[:,hosts]
    delta=means[hosts]-means[ap]
    return (v,v-delta,points[:,ap,None]+delta,v+(delta[gates.astype(int),None]-delta))
