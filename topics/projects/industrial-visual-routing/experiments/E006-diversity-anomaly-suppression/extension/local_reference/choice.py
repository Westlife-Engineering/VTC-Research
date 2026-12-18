"""Select one original formula, compensating for predicted normal score fluctuations."""
from itertools import product
import numpy as np

from common6 import ALL, require
from profiles import (ANCHOR, BASE, DESCRIPTION, FORMULA, HOST, KNN, centers,
                      retrieval, risk)

GATES=('post_three_1_0','post_three_3_0','post_three_6_0','cell_three_3_0','cell_four_3_0')
LEVELS=(1.5,2.,2.5,3.)
WIDTH=(1.,2.,4.)
SCALE=(0.,.5)
# alpha controls common background. gamma controls branch-specific normal residual.
MODES={'baseline':(0.,0.,1),'common':(1.,0.,0),'both':(1.,1.,0),'relative':(0.,1.,0),
       'half':(.5,0.,0),'double':(2.,0.,0),'reverse':(-1.,0.,0),
       'limited':(1.,0.,1),'bounded':(1.,1.,1)}
MIXED=('ST','A2_block_8','A2_block_16','A2_block_24','A3_mid_weight_0p75')
PURE=('AN','AN16','AP192','SETS_VLM','ADORE_SINGLE','ADORE_RANK')
MENUS={'all':FORMULA,'anomaly':PURE,'mixedA':MIXED,'diversity':('ST','D1_neighbors_5',
       'D1_neighbors_10','D2_slope_1p5'),'weight':('V','ST'),
       'deduction':('ST','B1','B_progress_linear_max_0p2','B_progress_linear_max_1',
                    'B_local_count_scale_2','DY'),
       'without_pure':tuple(a for a in FORMULA if a not in PURE)}
CONTROL='baseline'
FIRST=GATES[:2]
ATTR=('common','relative','both')
PROBES={}
LOOKUP={}


def add(group,signal,t,w,c,mode,descriptor='quantiles',k=6,menu='all'):
    key=(signal,t,w,c,mode,descriptor,k,menu)
    if key in LOOKUP:
        return
    name=f'LR{len(PROBES)+1:04}'
    alpha,gamma,clip=MODES[mode]
    LOOKUP[key]=name
    PROBES[name]=dict(arm=name,group=group,signal=signal,threshold=t,width=w,c=c,mode=mode,
                     feature=descriptor,k=k,menu=menu,alpha=alpha,gamma=gamma,clip=clip)


for config in product(GATES,LEVELS,WIDTH,SCALE,MODES):
    add('core',*config)
for gate,mode,desc,k in product(FIRST,ATTR,DESCRIPTION,KNN):
    add('neighbors',gate,2.,2.,.5,mode,desc,k)
for gate,mode,menu in product(FIRST,(CONTROL,*ATTR),tuple(MENUS)[1:]):
    add('components',gate,2.,2.,.5,mode,menu=menu)
for c,mode in product(SCALE,(CONTROL,'common','both','relative','reverse')):
    add('blind','constant',2.,2.,c,mode)


def key(gate=GATES[0],t=2.,w=2.,c=.5,mode='common',desc='quantiles',k=6,menu='all'):
    return LOOKUP[gate,t,w,c,mode,desc,k,menu]


def variant(a,**changes):
    spec={**PROBES[a],**changes}
    return LOOKUP[tuple(spec[f] for f in ('signal','threshold','width','c','mode','feature','k','menu'))]


def local_baseline(a):
    return variant(a,mode=CONTROL,feature='quantiles',k=6)


P3=key(mode=CONTROL)
PRIMARY=tuple(key(gate,mode=mode) for gate,mode in product(FIRST,('common','both')))
PATHS=tuple(PROBES)
ONLY=tuple('ONLY_'+a for a in PATHS)
REM=tuple('REM_'+a for a in PATHS)
ARM_IDS=ALL+PATHS+ONLY+REM
# These assignments must be identical to the corresponding historical P3 per-image choices.
REPLAY={key(gate,t=t,c=c,mode=CONTROL):
        f'Z{int(t*2)}_{gate}_'+('above' if c else 'avg')
        for gate,t,c in product(GATES[:3],LEVELS,SCALE)}
require(len(ARM_IDS)==len(set(ARM_IDS)) and len(PROBES)==1228
        and set(REPLAY.values())<=set(risk.ACTIVE) and REPLAY[P3]=='Z4_post_three_1_0_above',
        'strategy inventory')


def inventory():
    return dict(endpoints=list(FORMULA),menus={k:list(v) for k,v in MENUS.items()},
                schemes=list(PROBES.values()),arms=list(ARM_IDS),primary=list(PRIMARY),
                witnesses=REPLAY,anchor=P3)


def references(raw,n):
    # Direct evaluation of the fitted per-product robust P3 image signal.
    return {key:risk.normalized(raw[key],n)[n:]/1.4826 for key in GATES}


def target(z,threshold,width,clip):
    v=.5+(z-threshold)/width
    return np.clip(v,0.,1.) if clip else v


def normal_terms(scores,neighbors):
    # Decompose local minus global mean into a common term and an arm residual.
    # Always use all 20 endpoints to define the common term, even under a restricted menu.
    mu=scores.mean(0)
    local=scores[neighbors].mean(1)
    delta=local-mu
    background=delta.mean(1,keepdims=True)
    return background,delta-background


def assign(z,scores,order,*,specs=PROBES):
    n=len(z[GATES[0]])
    require(scores.shape[1]==len(FORMULA) and np.isfinite(scores).all()
            and all(len(arr)==n and np.isfinite(arr).all() for arr in z.values()),'local reference inputs')
    cached={}
    for f,ids in order.items():
        require(ids.shape==(n,12) and ids.dtype.kind in 'iu' and ids.min()>=0 and ids.max()<len(scores)
                and np.all(np.diff(np.sort(ids,axis=1),axis=1)>0),'retrieval shape or order')
        for k in KNN:
            cached[f,k]=normal_terms(scores,ids[:,:k])
    require(set(order)==set(DESCRIPTION),'missing retrieval')
    mu=scores.mean(0)
    sd=scores.std(0)
    available={key:np.array([FORMULA.index(a) for a in FORMULA if a in arms]) for key,arms in MENUS.items()}
    chosen=np.empty((n,len(specs)),dtype=np.int16)
    for j,(a,config) in enumerate(specs.items()):
        k=config['k']
        c=config['c']
        b,r=cached[config['feature'],k]
        columns=available[config['menu']]
        ref=(mu+c*sd)[columns]
        potential=ref[None,:]+config['alpha']*b+config['gamma']*r[:,columns]
        signal=config['signal']
        u=.5*np.ones(n) if signal=='constant' else target(
            z[signal],config['threshold'],config['width'],config['clip'])
        expected=ref.min()+(ref.max()-ref.min())*u
        chosen[:,j]=columns[np.abs(potential-expected[:,None]).argmin(1)]
    nuisance=cached['quantiles',6][0][:,0]
    return HOST[chosen].astype(np.int16),mu[chosen]-mu[ANCHOR],nuisance


def route(x,normal,scores):
    n=len(normal)
    require(n==len(scores) and scores.shape==(n,len(FORMULA)),'wrong reference membership')
    desc=dict(retrieval(x,normal))
    z=references(risk.signals(x,normal),n)
    choice,shift,u=assign(z,scores,desc)
    return choice,shift,np.column_stack([u,*z.values()]),np.stack(
           [desc[d] for d in DESCRIPTION],axis=1).astype(np.int16)


def gather(old,choices,shift):
    require(old.shape==(len(choices),len(ALL)) and old.dtype==np.float64 and np.isfinite(old).all()
            and shift.shape==choices.shape==(len(old),len(PROBES)) and np.isin(choices,HOST).all()
            and np.isfinite(shift).all(),'wrong query scores')
    actual=np.take_along_axis(old,choices,axis=1)
    result=np.column_stack((old,actual,old[:,[ALL.index('AP192')]]+shift,actual-shift))
    require(result.shape==(len(old),len(ARM_IDS)) and np.isfinite(result).all(),'replay shape')
    return result
