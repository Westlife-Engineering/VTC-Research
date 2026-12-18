"""P9b. Vary the image statistic and how it sets the target of a single formula response."""
from itertools import product
from pathlib import Path
import sys
import numpy as np

from common6 import ALL, R, require

DIR=Path(__file__).resolve().parent
OUT=DIR/'results'
RUN=R/'extension/elastic'
for part in (DIR.parent,DIR.parent/'local_reference',DIR.parent/'map_shape'):
    sys.path.insert(0,str(part))
import shape as m
import choice as past
from profiles import HOST, FORMULA, ANCHOR

T=(-4.,-2.,-1.,0.,.5,1.,1.25,1.5,1.75,2.,2.25,2.5,2.75,3.,3.5,4.,5.,6.,8.,12.,16.,24.,32.)
W=(0.,.0625,.125,.25,.5,1.,2.,4.,8.,16.,32.,64.)
C=(-32.,-16.,-8.,-4.,-2.,-1.645,-1.,-.5,-.25,-.125,0.,.125,.25,.5,1.,1.645,2.,4.,8.,16.,32.)
LATE=m.INDEX['window','late',2,1.]
REF=(m.P3,m.PREV,LATE,m.INDEX['shape','three',3,1.])
SEEN={}
DESIGN={}


def add(signal,t=2.,w=2.,c=.5,group='field'):
    key=(signal,t,w,c)
    if key not in SEEN:
        a=f'EL{len(SEEN)+1:04}'
        SEEN[key]=a
        DESIGN[a]=dict(arm=a,group=group,signal=signal,family=m.DESIGN[signal]['family'],
            threshold=t,width=w,c=c)
    return SEEN[key]


for u in m.PATHS:
    add(u)
for u,t,w,c in product(REF,T,W,(0.,.5)):
    add(u,t,w,c,'position')
for u,t,w,c in product(REF,(1.,2.,4.),(0.,2.,8.),C):
    add(u,t,w,c,'profile')


def lookup(signal=m.P3,t=2.,w=2.,c=.5):
    return SEEN[signal,t,w,c]


def change(a,**changes):
    q={**DESIGN[a],**changes}
    return lookup(q['signal'],q['threshold'],q['width'],q['c'])


P3=lookup()
PRIMARY=tuple(lookup(u) for u in (*m.FOCUS,LATE,m.INDEX['window','late',2,.5]))
PATHS=tuple(DESIGN)
ONLY=tuple('ONLY_'+a for a in PATHS)
REM=tuple('REM_'+a for a in PATHS)
ARMS=ALL+PATHS+ONLY+REM
REFERENCE={}
for a,v in DESIGN.items():
    sign=v['signal']
    linked=m.WITNESS.get(sign,'')[4:]
    if linked in past.GATES and v['threshold'] in past.LEVELS and v['width'] in past.WIDTH and v['c'] in past.SCALE:
        REFERENCE[a]=past.key(linked,t=v['threshold'],w=v['width'],c=v['c'],mode='baseline')
require(REFERENCE[P3]==past.P3 and len(set(ARMS))==len(ARMS)
        and set(REFERENCE.values())<=set(past.PATHS),'rule inventory')


def inventory():
    return dict(paths=list(DESIGN.values()),arms=list(ARMS),threshold=list(T),width=list(W),
                c=list(C),references=REFERENCE,profiles=list(REF),endpoints=list(FORMULA),
                priority=list(PRIMARY),previous=P3)


def fraction(z,t,w):
    if w==0.:
        return (z>=t).astype(np.float64)
    return np.clip(.5+(z-t)/w,0.,1.)


def route(features,y,spec=DESIGN):
    n=len(features)
    require(y.ndim==2 and y.shape[1]==len(FORMULA) and len(y)>=12 and np.isfinite(y).all()
            and features.shape==(n,len(m.PATHS)) and np.isfinite(features).all(),'normal scales')
    mu,sd=y.mean(0),y.std(0)
    h={c:mu+c*sd for c in C}
    signals={k:i for i,k in enumerate(m.PATHS)}
    table=np.empty((n,len(spec)),dtype=np.int16)
    for j,v in enumerate(spec.values()):
        s=h[v['c']]
        z=features[:,signals[v['signal']]]
        f=fraction(z,v['threshold'],v['width'])
        target=s.min()+(s.max()-s.min())*f
        table[:,j]=np.abs(s[None,:]-target[:,None]).argmin(1)
    return HOST[table].astype(np.int16),mu[table]-mu[ANCHOR]


def gather(old,choices,shift):
    require(old.shape==(len(choices),len(ALL)) and old.dtype==np.float64 and np.isfinite(old).all()
            and shift.shape==choices.shape==(len(old),len(PATHS)) and np.isin(choices,HOST).all()
            and np.isfinite(shift).all(),'replay inputs')
    actual=np.take_along_axis(old,choices,axis=1)
    values=np.column_stack((old,actual,old[:,[ALL.index('AP192')]]+shift,actual-shift))
    require(values.shape==(len(old),len(ARMS)) and np.isfinite(values).all(),'replay output')
    return values
