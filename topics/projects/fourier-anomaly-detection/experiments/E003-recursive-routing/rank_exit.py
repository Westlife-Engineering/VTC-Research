"""Independent normal calibration of a two-source decision with exact one-sided exits."""
from __future__ import annotations
from typing import NamedTuple
import numpy as np


class Ranks(NamedTuple):
    cal: np.ndarray
    test: np.ndarray
    total: np.ndarray


class Decision(NamedTuple):
    cutoff: np.ndarray
    alarm: np.ndarray
    call: np.ndarray
    reversed_call: np.ndarray
    exposed: np.ndarray
    exhaustive: np.ndarray


def ranks(cal,test,w):
    """Store only the number strictly below each value. No query can affect the fitted CDF."""
    assert cal.ndim==test.ndim==1 and np.isfinite(cal).all() and np.isfinite(test).all()
    assert w.ndim==2 and w.shape[1]==len(cal) and w.dtype.kind in "iu" and (w>=0).all()
    order=cal.argsort()
    hist=np.zeros((len(w),len(cal)+1),np.int32)
    np.cumsum(w[:,order],axis=1,dtype=np.int32,out=hist[:,1:])
    total=hist[:,-1].copy()
    assert (total>0).all()
    ordered=cal[order]
    return Ranks(hist[:,ordered.searchsorted(cal,"left")].copy(),
                 hist[:,ordered.searchsorted(test,"left")].copy(), total)


def indexed(values,nmax):
    assert values.ndim==2 and values.dtype.kind in "iu" and (values>=0).all()
    assert values.max()<=nmax
    return values+(nmax+1)*np.arange(len(values),dtype=np.int32)[:,None]


def histogram(values,w,nmax):
    assert w.shape==values.shape
    ix=indexed(values,nmax)
    a=np.bincount(ix.ravel(),weights=w.ravel(),minlength=len(ix)*(nmax+1))
    return a.reshape(len(ix),nmax+1).astype(np.int32)


def cut(cal,w,total):
    """For weighted rows, kth value with k=n-floor(n/20). Never split a tie."""
    nmax=int(total.max())
    h=histogram(cal,w,nmax)
    np.cumsum(h,axis=1,dtype=np.int32,out=h)
    assert np.array_equal(h[:,-1],total)
    return np.argmax(h>=(total-total//20)[:,None],axis=1).astype(np.int32)


def fit(x,y,w,and_gate):
    assert np.array_equal(x.total,y.total)
    assert (x.total==w.sum(1)).all()
    op=np.minimum if and_gate else np.maximum
    q=cut(op(x.cal,y.cal),w,x.total)
    assert ((q>=0)&(q<x.total)).all()
    return q


def expose(x,y,q,and_gate):
    """ranks x,y [resample,image], q [resample]. Only exposed and alarm may be deployed."""
    t=q[:,None]
    if and_gate:
        call=x>t
        reverse=y>t
        all_scores=np.minimum(x,y)
        observed=np.minimum(x,np.maximum(t,y))
    else:
        call=x<=t
        reverse=y<=t
        all_scores=np.maximum(x,y)
        observed=np.maximum(x,np.minimum(t+1,y))
    alarm=observed>t
    assert np.array_equal(alarm,all_scores>t)
    assert np.array_equal(observed[~call],x[~call])
    return Decision(q,alarm,call,reverse,observed,all_scores)


def lazy(x,y,q,and_gate):
    """Single fixed calibration, y is a callable requiring active positions only."""
    assert x.ndim==1 and x.dtype.kind in "iu" and (x>=0).all() and q>=0
    use=x>q if and_gate else x<=q
    s=x.copy()
    if use.any():
        second=y(np.flatnonzero(use))
        assert second.shape==s[use].shape and second.dtype.kind in "iu"
        if and_gate:
            s[use]=np.minimum(s[use],np.maximum(q,second))
        else:
            s[use]=np.maximum(s[use],np.minimum(q+1,second))
    return s


def rank_auc(score,y,w):
    """Sample-specific ranking. W is the paired set of query group multiplicities."""
    assert score.shape==w.shape and y.shape==(len(score.T),) and y.dtype==bool
    if not y.any() or y.all():
        return np.full(len(w),np.nan)
    neg=histogram(score[:,~y],w[:,~y],int(score.max()))
    at=score[:,y]
    ties=np.take_along_axis(neg,at,axis=1)
    np.cumsum(neg,axis=1,out=neg)
    wins=np.take_along_axis(neg,at,axis=1)-.5*ties
    den=neg[:,-1].astype(np.float64)*w[:,y].sum(1)
    return np.divide((wins*w[:,y]).sum(1),den,where=den>0,out=np.full(len(w),np.nan))


def verify_calibration(x,y,q,w,and_gate):
    view=expose(x.cal,y.cal,q,and_gate)
    assert np.array_equal(q,cut(view.exposed,w,x.total))
    n=(w*view.alarm).sum(1)
    h=(w*(view.exposed==q[:,None])).sum(1)
    allowed=x.total//20
    assert ((n<=allowed)&(n+h>allowed)).all()
    return view,n,h


def deletion_alarms(cal,groups,offset):
    result=np.full(cal.shape[1],-1,np.int8)
    assert cal.shape[0]==offset+len(groups)
    for j,name in enumerate(sorted(groups)):
        cols=groups[name]
        assert (result[cols]==-1).all()
        result[cols]=cal[offset+j,cols]
    assert (result>=0).all()
    return result.astype(bool)
