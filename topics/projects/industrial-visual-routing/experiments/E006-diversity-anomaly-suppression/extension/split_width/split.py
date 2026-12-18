"""P20. Untie the response slope below and above a product-normalized risk threshold."""
from itertools import product
from pathlib import Path
import sys

import numpy as np
from common6 import ALL, R, require

DIR=Path(__file__).resolve().parent
OUT=DIR/'results'
RUN=R/'extension/split_width'
sys.path[:0]=[str(DIR.parent),str(DIR.parent/'elastic')]
import response_scale as base
from response_scale import m,FORMULA,HOST,ANCHOR

# Names and positions are part of the scientific identity. 'flat' explicitly means one half.
W=(0.,2.**-20,.0625,.25,1.,2.,4.,8.,16.,32.,128.,4096.,2.**24,'flat')
BUNDLE=('MS1339','MS0025','MS0924','MS1266')
# signal, t, c, old reference width or a fixed width for new contexts
SETTINGS=(
    ('MS0165',.5,0.,16.),('MS0165',2.5,.5,16.),('MS0165',3.,.5,16.),
    ('MS0740',1.,-.25,8.),('MS0740',1.,-.125,8.),('MS0740',1.,2.,8.),
    ('MS1339',2.,.5,2.),('MS0580',2.,.5,2.),
    ('MS1266',2.25,.5,2.),('MS0924',1.375,.5,2.),
    ('mean',1.25,.5,2.),('minimum',2.,.5,2.))
WIDTHS=tuple(product(W,W))
SIZE=len(WIDTHS)
DESIGN={}
SEEN={}
CHECKS={}
for ctx,(signal,t,c,ref) in enumerate(SETTINGS):
    for low,high in WIDTHS:
        arm=f'SW{len(DESIGN):04}'
        DESIGN[arm]=dict(arm=arm,context=ctx,signal=signal,threshold=t,c=c,
                         low=low,high=high,reference_width=ref)
        SEEN[ctx,low,high]=arm
        if low==high and (signal,t,low,c) in base.SEEN:
            CHECKS[arm]=base.lookup(signal,t,low,c)

PATHS=tuple(DESIGN)
ONLY=tuple('ONLY_'+a for a in PATHS)
REM=tuple('REM_'+a for a in PATHS)
ARMS=ALL+PATHS+ONLY+REM
P3=SEEN[6,2.,2.]
REFERENCE={a:base.REFERENCE[b] for a,b in CHECKS.items() if b in base.REFERENCE}
ORIGINS=tuple(SEEN[i,w,w] for i,(*_,w) in enumerate(SETTINGS))
require(len(ARMS)==len(set(ARMS))==7120 and len(PATHS)==2352 and CHECKS[P3]==base.P3
        and P3 in REFERENCE and tuple(CHECKS[a] for a in ORIGINS[:6])==
        ('EL3181','EL3349','EL3397','EL4006','EL4007','EL4012'),'wrong P20 inventory')


def inventory():
    return dict(arms=list(ARMS),paths=list(DESIGN.values()),widths=list(W),
                formulas=list(FORMULA),bundle=list(BUNDLE),checks=CHECKS,previous=P3,
                old=REFERENCE,origins=list(ORIGINS))


def fields(x):
    require(x.ndim==2 and x.shape[1]==len(m.PATHS) and x.dtype==np.float64 and np.isfinite(x).all(),
            'P20 signal matrix')
    names=tuple(dict.fromkeys(s for s,*_ in SETTINGS if s.startswith('MS')))
    z={s:x[:,m.PATHS.index(s)] for s in names}
    four=x[:,[m.PATHS.index(s) for s in BUNDLE]]
    return dict(z,mean=four.mean(1),minimum=four.min(1))


def width_fraction(z,t,w):
    if w=='flat':
        return np.full_like(z,.5)
    return base.fraction(z,t,w)


def panel(z,t,h):
    require(z.ndim==1 and np.isfinite(z).all() and h.shape==(len(HOST),) and np.isfinite(h).all(),
            'bad split coordinates')
    # Both counterfactual sides are computed for all images without using query answers.
    choices=np.empty((len(z),len(W)),np.int16)
    for i,w in enumerate(W):
        f=width_fraction(z,t,w)
        target=h.min()+(h.max()-h.min())*f
        choices[:,i]=np.abs(h[None,:]-target[:,None]).argmin(1)
    return choices


def route(x,y):
    require(y.shape[1]==len(FORMULA) and len(y)>=12 and np.isfinite(y).all(),'normal response')
    signals=fields(x)
    mu,sd=y.mean(0),y.std(0)
    output=np.full((len(x),len(SETTINGS),len(W),len(W)),-1,dtype=np.int16)
    for i,(s,t,c,_) in enumerate(SETTINGS):
        z=signals[s]
        code=panel(z,t,mu+c*sd)
        output[:,i]=np.where((z<t)[:,None,None],code[:,:,None],code[:,None,:])
    idx=output.reshape(len(x),len(PATHS))
    require(idx.min()>=0 and idx.max()<len(HOST),'missing route')
    return HOST[idx].astype(np.int16),mu[idx]-mu[ANCHOR]


def gather(old,choices,shift):
    require(old.shape==(len(choices),len(ALL)) and old.dtype==np.float64 and np.isfinite(old).all()
            and shift.shape==choices.shape==(len(old),len(PATHS)) and np.isin(choices,HOST).all()
            and np.isfinite(shift).all(),'P20 gather')
    scores=np.take_along_axis(old,choices,axis=1)
    return np.column_stack((old,scores,old[:,[ALL.index('AP192')]]+shift,scores-shift))
