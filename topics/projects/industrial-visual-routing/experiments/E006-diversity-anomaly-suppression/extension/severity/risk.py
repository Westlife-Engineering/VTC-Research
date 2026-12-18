"""Preserve absolute anomaly magnitudes, independently vary layer fusion and trigger scale."""
from itertools import product
from pathlib import Path
import sys

import numpy as np
from common6 import ALL, R, require

DIR=Path(__file__).resolve().parent
RUN=R/'extension/severity'
OUT=DIR/'results'
sys.path.insert(0,str(DIR.parent/'context'))
import routing as previous
from evidence import above, features, top
import policy

FORMULA=previous.FORMULA
COLUMNS=previous.COLS
ANCHOR=previous.ANCHOR
BANDS={'0':(0,),'8':(1,),'16':(2,),'24':(3,),'8.16':(1,2),'8.24':(1,3),
       '16.24':(2,3),'three':(1,2,3),'four':(0,1,2,3)}
K=(1,3,6,12,24,48)
PROFILE={'minus':-1.645,'below':-.5,'avg':0.,'above':.5,'plus':1.645}
QUANT=(26,28,29,30,31)
STANDARD=(2,3,4,5,6,8)  # half-standard-deviations
DIRECT={}
ACTIVE={}
for label,layers in BANDS.items():
    for mode in (('raw',) if len(layers)==1 else ('raw','cell','post','sd')):
        for k,weight in product(K,(0,1)):
            a=f'{mode}_{label}_{k}_{weight}'
            DIRECT[a]=dict(arm=a,group='pooling',mode=mode,layers=label,k=k,background=weight)
for label,mode,k,weight in product(('three','16.24'),('post','raw'),(3,6,12),(.5,1.5,2.)):
    a=f'{mode}_{label}_{k}_{weight:g}'
    DIRECT[a]=dict(arm=a,group='background',mode=mode,layers=label,k=k,background=weight)
for a in ('align1','support6'):
    DIRECT[a]=dict(arm=a,group='prior',mode=a,layers='three',k=1 if a=='align1' else 6,background=0)
SIGNALS=('align1','support6','post_three_6_0','post_three_3_0','post_three_6_1',
         'post_16.24_12_1','raw_three_6_1','post_16.24_6_0','post_three_1_0')
for key,kind in product(SIGNALS,('Q','Z')):
    for t,criterion in product(QUANT if kind=='Q' else STANDARD,PROFILE):
        a=f'{kind}{t}_{key}_{criterion}'
        ACTIVE[a]=dict(arm=a,group=kind,signal=key,threshold=t/(32. if kind=='Q' else 2.),
                       profile=criterion,scale=PROFILE[criterion])

PATHS=tuple(ACTIVE)
DETECTORS=tuple('DET_'+a for a in DIRECT)
ONLY=tuple('ONLY_'+a for a in ACTIVE)
REMOVED=tuple('REM_'+a for a in ACTIVE)
ADDED=PATHS+DETECTORS+ONLY+REMOVED
ARM_IDS=ALL+ADDED
PRIMARY=('Q29_post_three_6_0_avg','Q29_post_three_6_1_avg',
         'Z5_post_16.24_12_1_avg','Z6_post_three_6_1_avg','Q29_align1_minus')
PRIOR=('Q29_align1_avg','Q28_support6_avg')
DIAG=('DET_post_three_6_0','DET_post_three_6_1','DET_post_16.24_12_1',
      'DET_raw_three_6_1','DET_post_three_1_0')
require(len(ARM_IDS)==len(set(ARM_IDS))==1875 and len(ACTIVE)==495 and len(DIRECT)==326,
        'severity inventory')
require(set(SIGNALS)<=set(DIRECT) and set(PRIMARY+PRIOR)<=set(ACTIVE) and set(DIAG)<=set(DETECTORS),
        'severity focus')


def inventory():
    return dict(paths=list(ACTIVE.values()),direct=list(DIRECT.values()),names=list(ARM_IDS),
            focus=list(PRIMARY),diagnostic=list(DIAG),previous=list(PRIOR),endpoints=list(FORMULA))


def normalized(x,n,axes=0,scale='mad'):
    if scale=='sd':
        loc=np.mean(x[:n],axis=axes,keepdims=True)
        disp=np.std(x[:n],axis=axes,keepdims=True)
    else:
        loc=np.median(x[:n],axis=axes,keepdims=True)
        disp=np.median(abs(x[:n]-loc),axis=axes,keepdims=True)
    return (x-loc)/np.maximum(1.e-8,disp)


def signals(query,normal):
    prior,_=features(query,normal)
    n=len(normal)
    u=np.concatenate((normal,query)).astype(np.float64)
    z=normalized(u,n,(0,2))
    means=u.mean(2)
    sorted_input=np.sort(u,axis=2)
    pool={k:sorted_input[:,:,-k:].mean(2) for k in K}
    aligned={}
    after={}
    out={}
    for a,v in DIRECT.items():
        mode,label,k,g=v['mode'],v['layers'],v['k'],v['background']
        ix=BANDS[label]
        if v['group']=='prior':
            out[a]=prior[mode]
        elif len(ix)==1:
            out[a]=pool[k][:,ix[0]]-g*means[:,ix[0]]
        elif mode in ('raw','cell'):
            if (mode,label) not in aligned:
                base=u if mode=='raw' else z
                field=base[:,ix].mean(1)
                aligned[mode,label]=np.sort(field,axis=1),field.mean(1)
            values,ref=aligned[mode,label]
            out[a]=values[:,-k:].mean(1)-g*ref
        else:
            if (mode,k,g) not in after:
                after[mode,k,g]=normalized(pool[k]-g*means,n,scale='sd' if mode=='sd' else 'mad')
            out[a]=after[mode,k,g][:,ix].mean(1)
    require(all(np.isfinite(f).all() for f in out.values()),'nonfinite risk')
    return out


def ramp(value,n,kind,t):
    if kind=='Q':
        return np.clip(.5+(above(value,n)/n-t)/(2*(1.-t)),0.,1.)
    require(kind=='Z','unknown scale')
    return np.clip(.5+(normalized(value,n)[n:]/1.4826-t)*.5,0.,1.)


def choose(values,measurements):
    n=len(measurements)
    require(measurements.shape==(n,len(FORMULA)) and np.isfinite(measurements).all() and n>=2,
            'normal responses')
    mu=measurements.mean(0)
    sd=measurements.std(0)
    scores={name:mu+c*sd for name,c in PROFILE.items()}
    u={}
    selection=[]
    for v in ACTIVE.values():
        key=(v['signal'],v['group'],v['threshold'])
        if key not in u:
            u[key]=ramp(values[key[0]],n,*key[1:])
        vec=scores[v['profile']]
        target=vec.min()+(vec.max()-vec.min())*u[key]
        selection.append(np.abs(vec[None,:]-target[:,None]).argmin(1))
    local=np.column_stack(selection)
    return COLUMNS[local],mu[local]-mu[ANCHOR]


def route(query,normal,measurements):
    require(len(normal)==len(measurements),'normal axes')
    columns=signals(query,normal)
    choice,offset=choose(columns,measurements)
    direct=np.column_stack([v[len(normal):] for v in columns.values()])
    require(direct.shape==(len(query),len(DIRECT)) and choice.shape==offset.shape==(len(query),len(PATHS)),
            'resolution')
    return choice,direct,offset


def gather(old,choice,direct,offset):
    require(old.shape==(len(choice),len(ALL)) and np.isin(choice,COLUMNS).all(),'invalid lookup')
    actual=np.take_along_axis(old,choice,axis=1)
    values=np.column_stack([old,actual,direct,old[:,[ALL.index('AP192')]]+offset,actual-offset])
    require(values.shape==(len(old),len(ARM_IDS)) and np.isfinite(values).all()
            and values.dtype==np.float64,'score geometry')
    return values
