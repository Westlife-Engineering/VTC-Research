"""Exact distribution under independent image-level randomization, up to FP64 roundoff."""
import ctypes as ct
from pathlib import Path
import numpy as np

from common6 import R, require

LIB=R/'extension/equal_support/cut.so'
I=np.ctypeslib.ndpointer(dtype=np.int32,ndim=1,flags='C_CONTIGUOUS')
F=np.ctypeslib.ndpointer(dtype=np.float64,ndim=2,flags='C_CONTIGUOUS')


def cutoff_cdf(answer,prob):
    """At score s, P(cut <= s) equals P(at most floor(n/20) calibration scores are > s)."""
    n,k=answer.shape
    b=prob.shape[1]
    require(n>0 and k>0 and b>0 and prob.shape==(n,b,k) and np.isfinite(answer).all()
            and np.isfinite(prob).all() and prob.min()>=0 and np.max(abs(prob.sum(2)-1.))<1.e-11,
            'invalid calibration experiment')
    rank=(95*n+99)//100-1
    low=np.sort(answer.min(1))[rank]
    high=np.sort(answer.max(1))[rank]
    support=np.unique(answer[(answer>=low)&(answer<=high)])
    ordered=(-answer.ravel()).argsort(kind='stable')
    at=np.searchsorted(-answer.ravel()[ordered],-support[::-1],side='left').astype(np.int32)
    source=ordered//k
    weights=np.ascontiguousarray(prob[source,:,ordered%k],dtype=np.float64)
    values=np.empty((len(at),b))
    library=ct.CDLL(str(LIB))
    f=library.tail_cdf
    f.restype=ct.c_int
    f.argtypes=[ct.c_int]*5+[I,I,F,F]
    ret=f(n,b,n*k,len(at),n-1-rank,source.astype(np.int32),at,weights,values)
    require(ret==0 and np.isfinite(values).all() and values.min()>=0. and values.max()<=1.+1.e-10
            and (np.diff(values,axis=0)<=1.e-10).all() and np.max(abs(values[0]-1.))<1.e-10,
            'calibration law')
    cdf=np.maximum.accumulate(np.minimum(values[::-1],1.),axis=0)
    cdf[-1]=1.
    return support,cdf


def above(answer,prob,law):
    """Expected per-image alarm probability, strict cut, no coupling across splits."""
    support,cdf=law
    n,k=answer.shape
    require(prob.shape==(n,cdf.shape[1],k) and np.all(np.diff(support)>0.) and
            (np.diff(cdf,axis=0)>=0.).all() and len(support)==len(cdf)
            and np.isfinite(answer).all() and np.isfinite(prob).all() and prob.min()>=0.
            and np.max(np.abs(prob.sum(-1)-1))<1.e-10,'alarm shape')
    where=np.searchsorted(support,answer,side='left')
    padded=np.vstack((np.zeros(cdf.shape[1]),cdf))
    return np.einsum('nba,nab->nb',prob,padded[where])
