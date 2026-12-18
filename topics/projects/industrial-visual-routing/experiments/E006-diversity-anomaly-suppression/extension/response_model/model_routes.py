"""Candidate-aware route policy. Normal-response interpolation never alters an answer."""
from itertools import product
import numpy as np

from common6 import ALL, require
import appearance
from prediction import GLOBAL, METHODS, RES, predict
from profiles import ANCHOR, FORMULA, HOST, risk
import choice as past

SIG=(past.GATES[0],past.GATES[1],past.GATES[3])
DEFAULT=('all',10.)
SHARED=('all',1.)
# Mode parameters are common correction, route correction, adaptive range and clipping.
MODES={'global':(0.,0.,0,1),'relative':(0.,1.,0,0),'common':(1.,0.,0,0),
       'joint':(1.,1.,0,0),'anti':(0.,-1.,0,0),'reverse':(-1.,0.,0,0),
       'reverse_joint':(-1.,1.,0,0),'damped':(0.,.5,0,0),'boost':(0.,2.,0,0),
       'relative_clip':(0.,1.,0,1),'adaptive':(0.,1.,1,1),
       'adaptive_anti':(0.,-1.,1,1),'adaptive_boost':(0.,2.,1,1),
       'adaptive_joint':(1.,1.,1,0),'adaptive_reverse':(-1.,1.,1,0)}
DESIGN={}
LOOKUP={}
FIELDS=('signal','threshold','width','c','mode','input','ridge','scene','strength','menu')


def add(group,sig,t,w,c,mode,res=DEFAULT,common=SHARED,menu='all'):
    name=f'RM{len(DESIGN)+1:04}'
    key=(sig,t,w,c,mode,*res,*common,menu)
    if key in LOOKUP:
        return
    alpha,gamma,flex,clip=MODES[mode]
    DESIGN[name]=dict(arm=name,group=group,**dict(zip(FIELDS,key)),alpha=alpha,
                      gamma=gamma,adaptive_range=flex,clip=clip)
    LOOKUP[key]=name


for cfg in product(SIG,past.LEVELS,past.WIDTH,past.SCALE,MODES):
    add('core',*cfg)
for signal in (SIG[0],SIG[-1]):
    for key,r,mode in product(RES,METHODS,('relative','adaptive')):
        add('exposure',signal,2.,2.,.5,mode,res=(key,r))
    for key,r,mode in product(GLOBAL,METHODS,('common','reverse')):
        add('scene',signal,2.,2.,.5,mode,common=(key,r))
    for menu,mode in product(tuple(past.MENUS)[1:],('global','relative','adaptive','joint')):
        add('restricted',signal,2.,2.,.5,mode,menu=menu)
for mode in ('global','relative','adaptive','joint','reverse_joint'):
    add('blind','fixed',2.,2.,.5,mode)


def get(signal=SIG[0],t=2.,w=2.,c=.5,mode='global',menu='all'):
    return LOOKUP[(signal,t,w,c,mode,*DEFAULT,*SHARED,menu)]


def change(a,**kw):
    rec={**DESIGN[a],**kw}
    return LOOKUP[tuple(rec[k] for k in FIELDS)]


def matched(a):
    return change(a,mode='global',input=DEFAULT[0],ridge=DEFAULT[1],
                  scene=SHARED[0],strength=SHARED[1])


P3=get()
PRIMARY=tuple(get(sig,mode=mode) for sig,mode in product((SIG[0],SIG[-1]),('relative','adaptive','joint')))
PATHS=tuple(DESIGN)
ONLY=tuple('ONLY_'+a for a in PATHS)
REM=tuple('REM_'+a for a in PATHS)
ARMS=ALL+PATHS+ONLY+REM
REFERENCE={a:past.key(r['signal'],r['threshold'],r['width'],r['c'],mode='baseline',menu=r['menu'])
           for a,r in DESIGN.items() if r['mode']=='global' and r['signal']!='fixed'
           and (r['menu']=='all' or r['signal'] in past.FIRST)}
require(len(ARMS)==len(set(ARMS)) and len(REFERENCE)==78 and REFERENCE[P3]==past.P3,
        'response-interpolation inventory')
SPEC_E=tuple(sorted(set((v['input'],v['ridge']) for v in DESIGN.values())))
SPEC_B=tuple(sorted(set((v['scene'],v['strength']) for v in DESIGN.values())))


def inventory():
    return dict(endpoints=list(FORMULA),menus={k:list(v) for k,v in past.MENUS.items()},
                arms=list(ARMS),policies=list(DESIGN.values()),anchor=P3,
                primary=list(PRIMARY),witnesses=REFERENCE)


def assign(fields,scores,relative,common,*,specs=DESIGN):
    n=len(fields[SIG[0]])
    require(scores.ndim==2 and scores.shape[1]==len(FORMULA) and np.isfinite(scores).all()
            and all(np.isfinite(a).all() and len(a)==n for a in fields.values())
            and all(a.shape==(n,len(FORMULA)) and np.isfinite(a).all() for a in relative.values())
            and all(a.shape==(n,1) and np.isfinite(a).all() for a in common.values()),
            'interpolation input')
    mu=scores.mean(0)
    sd=scores.std(0)
    menu={k:np.array([FORMULA.index(a) for a in FORMULA if a in arms])
          for k,arms in past.MENUS.items()}
    lookup={}
    selected=np.empty((n,len(specs)),np.int16)
    for j,r in enumerate(specs.values()):
        key=tuple(r[k] for k in FIELDS[3:])
        if key not in lookup:
            use=menu[r['menu']]
            ref=(mu+r['c']*sd)[use]
            b=common[r['scene'],r['strength']]
            e=relative[r['input'],r['ridge']][:,use]
            center=ref[None,:]+r['gamma']*e
            low,high=(center.min(1),center.max(1)) if r['adaptive_range'] else (ref.min(),ref.max())
            lookup[key]=(use,center+r['alpha']*b,low,high)
        use,estimated,low,high=lookup[key]
        frac=.5 if r['signal']=='fixed' else past.target(
            fields[r['signal']],r['threshold'],r['width'],r['clip'])
        match=low+(high-low)*frac
        selected[:,j]=use[np.abs(estimated-np.asarray(match).reshape(-1,1)).argmin(1)]
    return HOST[selected].astype(np.int16),mu[selected]-mu[ANCHOR]


def route(maps,pixels,orders,y):
    n=len(y)
    require(orders.shape==(len(maps),len(FORMULA),192) and len(y)>=12,'reference dimension')
    e,b=predict(maps,pixels,orders,y,SPEC_E,SPEC_B)
    signals=risk.signals(maps[n:],maps[:n])
    z={k:risk.normalized(signals[k],n)[n:]/1.4826 for k in SIG}
    selected,offset=assign(z,y,e,b)
    aux=np.column_stack((b[SHARED],*z.values(),e[DEFAULT]))
    return selected,offset,aux


def gather(old,choice,offset):
    require(old.shape==(len(choice),len(ALL)) and old.dtype==np.float64 and np.isfinite(old).all()
            and offset.shape==choice.shape==(len(old),len(PATHS)) and np.isin(choice,HOST).all()
            and np.isfinite(offset).all(),'query observations')
    actual=np.take_along_axis(old,choice,axis=1)
    values=np.column_stack((old,actual,old[:,[ALL.index('AP192')]]+offset,actual-offset))
    require(values.shape==(len(old),len(ARMS)) and np.isfinite(values).all(),'readout')
    return values
