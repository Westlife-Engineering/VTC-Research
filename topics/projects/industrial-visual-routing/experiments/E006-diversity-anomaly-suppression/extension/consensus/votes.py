"""P18d. Do four anomaly statistics order the input better than one at fixed endpoint capacity?"""
from pathlib import Path
from itertools import product
import sys

import numpy as np

from common6 import ALL, R, require

DIR=Path(__file__).resolve().parent
OUT=DIR/'results'
RUN=R/'extension/consensus'
sys.path[:0]=[str(DIR.parent),str(DIR.parent/'transmission'),str(DIR.parent/'risk_proxy')]
import channel as prior
from channel import HOST, FORMULA, ANCHOR, T, m

SIGNALS=('MS1339','MS0025','MS0924','MS1266')
POOLED=('mean','median','minimum','maximum')
MERGED=tuple('merge'+str(i) for i in range(4))
PIVOT=tuple('pivot_'+k for k in SIGNALS)
MULTI=POOLED+MERGED+PIVOT
L4=('U4','Min4')
L2=('H','U')
SCHEMES=tuple(product(SIGNALS+MULTI,L4))+tuple(product(SIGNALS,L2))
P3='VT0000'
DESIGN={P3:dict(arm=P3,rule='previous',signal=m.P3,mode='P3',threshold=2.,levels=0)}
SEEN={}
CHECKS={P3:prior.P3}
for signal,mode in SCHEMES:
    rule=('single' if signal in SIGNALS else 'pool' if signal in POOLED
          else 'merge' if signal in MERGED else 'pivot')
    for t in T:
        a=f'VT{len(DESIGN):04d}'
        SEEN[signal,mode,t]=a
        DESIGN[a]=dict(arm=a,rule=rule,signal=signal,mode=mode,threshold=t,levels=prior.BINS[mode])
        if signal in SIGNALS:
            CHECKS[a]=prior.SEEN[signal,mode,t]

PATHS=tuple(DESIGN)
ONLY=tuple('ONLY_'+a for a in PATHS)
REM=tuple('REM_'+a for a in PATHS)
ARMS=ALL+PATHS+ONLY+REM
REFERENCE={P3:prior.REFERENCE[prior.P3]}
require(len(ARMS)==len(set(ARMS))==4027 and len(CHECKS)==529,'P18d inventory')


def inventory():
    return dict(paths=list(DESIGN.values()),arms=list(ARMS),checks=CHECKS,
                signals=list(SIGNALS),levels=list(T),endpoints=list(FORMULA),spacing=.75)


def levels(z,t):
    """All four-level rules and the four binary controls. Ties enter the upper level."""
    require(z.ndim==2 and z.shape[1]==4 and np.isfinite(z).all() and z.dtype==np.float64
            and t.ndim==1 and np.isfinite(t).all(),'P18d risk matrix')
    above=z[:,:,None]>=t
    votes=above.sum(axis=1,dtype=np.int8)
    values={s:v for s,v in zip(SIGNALS,z.T,strict=True)}
    values.update(mean=z.mean(1),median=np.median(z,axis=1),minimum=z.min(1),maximum=z.max(1))
    result={(s,4):prior.levels_for(r,4,t) for s,r in values.items()}
    for j,s in enumerate(SIGNALS):
        result[s,2]=above[:,j,:].astype(np.int8)
        result[MERGED[j],4]=votes-(votes>j)
        result[PIVOT[j],4]=np.where(above[:,j,:],np.maximum(1,votes-1),0)
    return result


def decisions(z,y):
    require(z.shape[1]==4 and y.shape[1]==len(FORMULA),'P18d inputs')
    book,mu,*_=prior.endpoints(y)
    out=levels(z,np.asarray(T))
    result=np.column_stack([book[mode][out[s,prior.BINS[mode]]] for s,mode in SCHEMES])
    require(result.shape==(len(z),len(PATHS)-1) and result.min()>=0 and result.max()<len(HOST),
            'P18d routing')
    return result,mu


def route(z,y,old):
    require(old.shape==(len(z),) and np.isin(old,HOST).all(),'P3 predecessor')
    ids,mu=decisions(z,y)
    inverse=np.full(len(ALL),-1)
    inverse[HOST]=np.arange(len(HOST))
    idx=np.column_stack((inverse[old],ids))
    return HOST[idx].astype(np.int16),mu[idx]-mu[ANCHOR]


def gather(old,choices,shift):
    require(old.shape==(len(choices),len(ALL)) and old.dtype==np.float64 and np.isfinite(old).all()
            and shift.shape==choices.shape==(len(old),len(PATHS)) and np.isin(choices,HOST).all()
            and np.isfinite(shift).all(),'P18d gather')
    actual=np.take_along_axis(old,choices,axis=1)
    return np.column_stack((old,actual,old[:,[ALL.index('AP192')]]+shift,actual-shift))
