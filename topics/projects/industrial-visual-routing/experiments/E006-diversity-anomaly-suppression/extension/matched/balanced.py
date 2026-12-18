"""One call per image. Match the normal mean exactly in expectation over a hash coin."""
from itertools import product
from hashlib import sha256
import numpy as np
from common6 import ALL, require
import utilities as u
from utilities import FORMULA, HOST, ANCHOR, OPS, KEY
from profiles import risk
import choice as old

BASE=('AP192','EL1339','EL0580','EL2170')
SEEDS=(42,314,2718)
FOCUS=(KEY['none',0.,0.],KEY['base',0.,4.],KEY['three',0.,4.],
       KEY['three',.1,4.],KEY['three',1.,4.],KEY['three',8.,4.],
       KEY['top',0.,6],KEY['top',0.,24])
ENVELOPE=(.015625,.0625,.25,.5)
PATTERNS=('high','low','rise','fall')
DESIGN={}
INDEX={}


def add(family,base,op,direction,cap,seed):
    sig=(base,op,direction,cap,seed)
    name=f'MT{len(DESIGN)+1:04}'
    require(sig not in INDEX,'duplicated configuration')
    DESIGN[name]=dict(arm=name,group=family,base=base,utility=op,direction=direction,cap=cap,seed=seed)
    INDEX[sig]=name


for b in BASE:
    if b!='AP192':
        add('parent',b,'none','parent',0.,0)
for b,op,s,seed in product(BASE,OPS,PATTERNS[:2],SEEDS):
    add('full',b,op,s,1.,seed)
for b,op,s,seed in product(BASE,FOCUS,PATTERNS[2:],SEEDS):
    add('risk',b,op,s,1.,seed)
for b,op,cap,s,seed in product(('AP192','EL0580'),FOCUS,ENVELOPE,PATTERNS[:2],SEEDS):
    add('limited',b,op,s,cap,seed)
for op,s in product(OPS,PATTERNS[:2]):
    add('free','AP192',op,s,-1.,0)


def key(base,op,mode='high',cap=1.,seed=42):
    return INDEX[base,op,mode,cap,seed]


ANCHORS={b:b if b=='AP192' else key(b,'none','parent',0.,0) for b in BASE}
P3=ANCHORS['EL1339']
PRIMARY=tuple(key(b,op) for b,op in product(('AP192','EL0580'),FOCUS))
REFERENCE={P3:old.P3}
PATHS=tuple(DESIGN)
ONLY=tuple('ONLY_'+a for a in PATHS)
REM=tuple('REM_'+a for a in PATHS)
ARMS=ALL+PATHS+ONLY+REM
BALANCED=tuple(a for a,v in DESIGN.items() if v['group'] in ('full','limited','risk'))
FREE=tuple(a for a,v in DESIGN.items() if v['group']=='free')
require(len(PATHS)==2113 and len(ARMS)==len(set(ARMS)) and len(FOCUS)==8,'matched inventory')


def changed(a,**kw):
    v={**DESIGN[a],**kw}
    return key(*(v[k] for k in ('base','utility','direction','cap','seed')))


def inventory():
    return dict(arms=list(ARMS),spec=list(DESIGN.values()),base=ANCHORS,host=list(FORMULA),
               focus=list(FOCUS),primary=list(PRIMARY),seeds=list(SEEDS),reference=REFERENCE)


def coins(hashes):
    require(len(hashes) and all(len(s)==64 for s in hashes),'image hashes')
    def number(h,seed):
        raw=sha256(f'E006.P11|{seed}|{h}'.encode('ascii')).digest()
        return (int.from_bytes(raw[:8],'big')>>11)*2.**-53
    return np.array([[number(h,seed) for seed in SEEDS] for h in hashes])


def supports(mu,j,cap=1.):
    """Extreme points of the simplex with one fixed first moment."""
    lo=[j]
    hi=[j]
    prob=[0.]
    target=mu[j]
    allowed=(np.abs(mu-target)<=cap*np.ptp(mu)+1.e-14)
    for k in np.flatnonzero(allowed&(mu==target)):
        if k!=j:
            lo.append(k)
            hi.append(k)
            prob.append(0.)
    for a,b in product(np.flatnonzero(allowed&(mu<target)),np.flatnonzero(allowed&(mu>target))):
        lo.append(a)
        hi.append(b)
        prob.append((target-mu[a])/(mu[b]-mu[a]))
    l,r,p=map(np.asarray,(lo,hi,prob))
    require(((p>=0.)&(p<=1.)).all() and
            np.max(np.abs(mu[l]+p*(mu[r]-mu[l])-target))<1.e-12,'unbalanced support')
    return l,r,p


def extrema(mu,base,utility,cap):
    """Per-image support optimum. Ties first keep the original deterministic endpoint."""
    n,k,h=utility.shape
    require(mu.shape==(h,) and base.shape==(n,) and base.min()>=0 and base.max()<h,'target indices')
    for j in np.unique(base):
        use=np.flatnonzero(base==j)
        l,r,p=supports(mu,j,cap)
        for start in range(0,len(use),64):
            ids=use[start:start+64]
            u=utility[ids]
            reward=u[:,:,l]+p*(u[:,:,r]-u[:,:,l])
            original=u[:,:,j]
            by_kind={}
            for sign,ix in [('high',reward.argmax(2)),('low',reward.argmin(2))]:
                val=np.take_along_axis(reward,ix[:,:,None],axis=2)[:,:,0]
                require((val>=original-1.e-12 if sign=='high' else val<=original+1.e-12).all(),'optimum order')
                by_kind[sign]=l[ix],r[ix],p[ix],val-original
            yield ids,by_kind


def route(utility,indices,high,coin,y):
    n=len(utility)
    require(utility.shape==(n,len(OPS),len(FORMULA)) and y.shape[1]==len(FORMULA)
          and high.shape==(n,) and high.dtype==bool and coin.shape==(n,len(SEEDS))
          and np.isfinite(y).all() and np.isfinite(utility).all() and set(indices)==set(BASE),
          'route inputs')
    mu=y.mean(0)
    # Components of the first-moment check and randomization spread remain diagnostics.
    q=np.full((n,len(PATHS)),-1,dtype=np.int16)
    variance=np.full_like(q,np.nan,dtype=np.float64)
    effect=np.full_like(variance,np.nan)
    paths={a:j for j,a in enumerate(PATHS)}
    ops={op:i for i,op in enumerate(OPS)}
    for b,base in indices.items():
        require(np.all((base>=0)&(base<len(FORMULA))),'base membership')
        if b!='AP192':
            j=paths[ANCHORS[b]]
            q[:,j]=base
            variance[:,j]=0.
            effect[:,j]=0.
        for cap in ([1.,*ENVELOPE] if b in ('AP192','EL0580') else [1.]):
            criteria=OPS if cap==1. else FOCUS
            sub=utility[:,[ops[a] for a in criteria]]
            for ids,by_kind in extrema(mu,base,sub,cap):
                for kind in PATTERNS if cap==1. else PATTERNS[:2]:
                    if kind in ('rise','fall'):
                        op_list=FOCUS
                        use=[ops[a] for a in FOCUS]
                        positive=high[ids,None] if kind=='rise' else ~high[ids,None]
                        l,r,p,g=[np.where(positive,A[:,use],B[:,use])
                                 for A,B in zip(by_kind['high'],by_kind['low'],strict=True)]
                    else:
                        op_list=criteria
                        l,r,p,g=by_kind[kind]
                    delta=mu[r]-mu[l]
                    require(np.max(abs(mu[l]+p*delta-mu[base[ids],None]))<=1.e-12,'query imbalance')
                    for si,seed in enumerate(SEEDS):
                        columns=[paths[key(b,op,kind,cap,seed)] for op in op_list]
                        region=np.ix_(ids,columns)
                        chosen=np.where(coin[ids,si,None]<p,r,l)
                        q[region]=chosen
                        variance[region]=p*(1.-p)*delta**2
                        effect[region]=g
    for sign,ix in (('high',utility.argmax(2)),('low',utility.argmin(2))):
        cols=[paths[key('AP192',op,sign,-1.,0)] for op in OPS]
        q[:,cols]=ix
        variance[:,cols]=0.
        effect[:,cols]=np.take_along_axis(utility,ix[:,:,None],axis=2)[:,:,0]-utility[:,:,ANCHOR]
    require((q>=0).all() and np.isfinite(variance).all() and np.isfinite(effect).all(),'unassigned choices')
    return HOST[q].astype(np.int16),mu[q]-mu[ANCHOR],variance,effect


def gather(old,choices,shift):
    require(old.shape==(len(choices),len(ALL)) and old.dtype==np.float64 and np.isfinite(old).all()
          and choices.shape==shift.shape==(len(old),len(PATHS)) and np.isin(choices,HOST).all()
          and np.isfinite(shift).all(),'lookup')
    actual=np.take_along_axis(old,choices,axis=1)
    result=np.column_stack((old,actual,old[:,[ALL.index('AP192')]]+shift,actual-shift))
    require(result.shape==(len(old),len(ARMS)) and np.isfinite(result).all(),'readout')
    return result
