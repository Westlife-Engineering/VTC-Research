"""P9. Spatial, tail and cross-layer alternatives for the A term. No query text scores."""
from functools import lru_cache
from itertools import product
import math
from pathlib import Path
import sys

import numpy as np
from common6 import ALL, R, require

DIR=Path(__file__).resolve().parent
OUT=DIR/'results'
RUN=R/'extension/map_shape'
for part in (DIR.parent,DIR.parent/'severity'):
    sys.path.insert(0,str(part))
import risk

LAYERS={'three':(1,2,3),'four':(0,1,2,3),'late':(2,3)}
LINK={'merger':('three',(0,)),'mid':('three',(2,)),'early':('late',(1,))}
TOP=(1,2,3,5,6,12,24,48,96,144,192,288,432,576)
GAIN=(-1.,-.5,0.,.25,.5,.75,1.,1.25,1.5,2.,4.)
BLEND=(-1.,-.25,.015625,.0625,.125,.25,.5,1.,2.,4.,8.,16.)
SIDE=(1,2,3,4,6,8,12,16,20,24)
TAIL=(.25,.1,.05,.01,.002,.0005)
TEMP=(0.,.0625,.125,.25,.5,1.,2.,4.,8.,16.,64.,'mean')
GATE=(0.,.25,.5,1.,2.,4.,8.,16.,'fixed')
WEIGHT=(.0625,.125,.25,.5,.75,1.)
SCALE=(1,3,6,12,24,48,96,192,288,576)
AREA=tuple(w*w for w in SIDE if w*w not in TOP)


def pool(field,k):
    return np.sort(field,axis=1)[:,-k:].mean(1)


def robust(x,n):
    return risk.normalized(x,n)/1.4826


def shape(x,n,eps=1.e-8):
    u=x.reshape(-1,24,24)
    tv=(np.abs(np.diff(u,axis=1)).sum((1,2))+np.abs(np.diff(u,axis=2)).sum((1,2)))/576.
    ph=np.column_stack((x.std(1),pool(x,5),tv))
    standardized=(ph-ph[:n].mean(0))/(ph[:n].std(0)+eps)
    return np.sqrt(np.square(standardized).sum(1)),ph


def summed(x):
    u=x.reshape(-1,24,24).cumsum(1).cumsum(2)
    return np.pad(u,((0,0),(1,0),(1,0)))


def boxes(a,w):
    return (a[:,w:,w:]-a[:,:-w,w:])-(a[:,w:,:-w]-a[:,:-w,:-w])


@lru_cache(None)
def surprise(k,p):
    """Return -ln Pr{X>=j}, j in [0,k]. A ranking score, no independence guarantee."""
    mass=np.array([math.lgamma(k+1)-math.lgamma(j+1)-math.lgamma(k-j+1)
                 +j*math.log(p)+(k-j)*math.log1p(-p) for j in range(k+1)])
    v=-np.logaddexp.accumulate(mass[::-1])[::-1]
    # Use the smaller tail. Direct summation of probabilities near one creates spurious ties.
    low=np.logaddexp.accumulate(mass)[:-1]
    use=low<math.log(.5)
    v[1:][use]=-np.log1p(-np.exp(low[use]))
    v[0]=0.
    return np.maximum(v,0.)


def fused(x,t):
    if t=='mean':
        return x.mean(1)
    peak=x.max(1)
    if not t:
        return peak
    return peak+t*np.log(np.exp((x-peak[:,None])/t).mean(1))


def blend(x,y,gamma,t):
    d=gamma if t=='fixed' else gamma/(1.+np.exp(np.minimum(700.,t-np.abs(x-y))))
    return (1.-d)*x+d*y


def descriptors():
    for label in LAYERS:
        for k,g in product(TOP,GAIN):
            if k!=576 or g==0:
                yield ('tail',label,k,g)
        yield ('shape',label,0,'pure')
        for k,a in product((1,3),BLEND):
            yield ('shape',label,k,a)
        for w,g in product(SIDE[1:-1],(0.,.5,1.)):
            yield ('window',label,w,g)
        for p in TAIL:
            for w in (*SIDE,'all'):
                yield ('cluster',label,w,p)
        yield ('cluster',label,'all','all')
        for g,t in product((0.,1.),TEMP):
            yield ('adaptive',label,t,g)
    for key,k,gamma,t in product(LINK,(1,3,6),WEIGHT,GATE):
        yield ('gate',key,k,gamma,t)
    for k,g in product((1,3,6,12,24,48),(0.,1.)):
        yield ('post','three',k,g)
    for label,k,g in product(LAYERS,AREA,(0.,.5,1.)):
        yield ('tail',label,k,g)


DESIGN={}
INDEX={}
for params in descriptors():
    family,field,level,value,*control=params
    arm=f'MS{len(DESIGN)+1:04}'
    INDEX[params]=arm
    DESIGN[arm]=dict(arm=arm,family=family,field=field,level=level,value=value,
                     threshold=control[0] if control else '')

PATHS=tuple(DESIGN)
ARMS=ALL+PATHS
WITNESS={INDEX['tail',key,k,g]:f'DET_cell_{tag}_{k}_{g}'
         for (key,tag),k,g in product((('three','three'),('late','16.24'),('four','four')),
                                      (1,3,6,12,24,48),(0,1))}
WITNESS.update({INDEX['post','three',k,g]:f'DET_post_three_{k}_{g}'
                for k,g in product((1,3,6,12,24,48),(0,1))})
PREV=INDEX['tail','three',3,0]
BASE=INDEX['post','three',6,0]
P3=INDEX['post','three',1,0]
FOCUS=tuple(INDEX[conf] for conf in (
    ('shape','three',1,1.),('shape','three',3,1.),('window','three',2,0.),
    ('cluster','three','all',.01),('adaptive','three',0.,0.),
    ('adaptive','three',1.,0.),('gate','early',3,.5,1.),('gate','merger',3,.5,1.)))
require(len(INDEX)==len(PATHS) and len(set(ARMS))==len(ARMS) and len(WITNESS)==48 and
        set(WITNESS.values())<=set(risk.DETECTORS),'field inventory')


def inventory():
    return dict(design=list(DESIGN.values()),arms=list(ARMS),witnesses=WITNESS,
                previous=PREV,global_score=BASE,focus=list(FOCUS),adaptive_k=list(SCALE))


def signals(query,normal):
    n=len(normal)
    require(query.shape[1:]==normal.shape[1:]==(4,576) and n>=12,'bad fields')
    u=np.concatenate((normal,query)).astype(np.float64)
    z=risk.normalized(u,n,(0,2))
    fields={key:z[:,ix].mean(1) for key,ix in LAYERS.items()}
    all_values={}
    def add(v,*params):
        a=INDEX[params]
        require(a not in all_values and v.shape==(len(u),),'repeated signal '+a)
        all_values[a]=v
    for label,x in fields.items():
        mu=x.mean(1)
        ordered=np.sort(x,axis=1)
        peaks={k:ordered[:,-k:].mean(1) for k in TOP+AREA}
        for k,g in product(TOP,GAIN):
            if k!=576 or g==0:
                add(peaks[k]-g*mu,'tail',label,k,g)
        for k,g in product(AREA,(0.,.5,1.)):
            add(peaks[k]-g*mu,'tail',label,k,g)
        dist,_=shape(x,n)
        add(dist,'shape',label,0,'pure')
        for k,a in product((1,3),BLEND):
            factor=peaks[k][:n].std()/(dist[:n].std()+1.e-8)
            add(peaks[k]+a*factor*dist,'shape',label,k,a)
        ii=summed(x)
        for w in SIDE[1:-1]:
            v=boxes(ii,w).max((1,2))/(w*w)
            for g in (0.,.5,1.):
                add(v-g*mu,'window',label,w,g)
        all_tail=[]
        for p in TAIL:
            threshold=np.quantile(x[:n],1.-p)
            counts=summed(x>threshold)
            by_width=[]
            for w in SIDE:
                peak=boxes(counts,w).max((1,2))
                strength=surprise(w*w,p)[peak]
                # Number of valid windows is specific to width.
                by_width.append(strength-2.*math.log(25-w))
                add(strength,'cluster',label,w,p)
            across=np.maximum.reduce(by_width)
            all_tail.append(across)
            add(across,'cluster',label,'all',p)
        add(np.maximum.reduce(all_tail),'cluster',label,'all','all')
        for g in (0.,1.):
            ks=SCALE if not g else SCALE[:-1]
            v=np.column_stack([robust(peaks[k]-g*mu,n) for k in ks])
            for t in TEMP:
                add(fused(v,t),'adaptive',label,t,g)
    for key,(main,aux) in LINK.items():
        for gamma,t in product(WEIGHT,GATE):
            field=blend(fields[main],z[:,aux].mean(1),gamma,t)
            ordered=np.sort(field,axis=1)
            for k in (1,3,6):
                add(ordered[:,-k:].mean(1),'gate',key,k,gamma,t)
    top=np.sort(u,axis=2)
    means=u.mean(2)
    for k,g in product((1,3,6,12,24,48),(0,1)):
        after=risk.normalized(top[:,:,-k:].mean(2)-g*means,n)
        add(after[:,LAYERS['three']].mean(1),'post','three',k,g)
    require(set(all_values)==set(PATHS),'grid mismatch')
    out=np.column_stack([all_values[a] for a in PATHS])
    require(np.isfinite(out).all(),'invalid risk')
    return out
