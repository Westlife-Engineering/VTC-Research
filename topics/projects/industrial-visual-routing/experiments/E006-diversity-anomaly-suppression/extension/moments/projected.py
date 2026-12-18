"""Moment-balanced alternatives to AP192 on image-specific sets of 19 other routes."""
from pathlib import Path
from itertools import product
from hashlib import sha256
import sys

import numpy as np
from common6 import R, ALL, require

DIR=Path(__file__).resolve().parent
OUT=DIR/'results'
RUN=R/'extension/moments'
sys.path.insert(0,str(DIR.parent/'matched'))
import replay_matched as parent
from utilities import FORMULA, HOST, ANCHOR, OPS, KEY
from profiles import normal_response
import choice as old

SEEDS=(42,314,2718,1618,577)
FOCUS=parent.design.FOCUS
GROUP=('count','mean','moments','cdf')
N=len(FORMULA)-1
KEEP=np.delete(np.arange(len(FORMULA)),ANCHOR)
COLS=HOST[KEEP]
LEVELS=np.array([i/8 for i in range(1,8)]+[.95])
TOL=1.e-7
P3='MP0000'
DESIGN={}
INDEX={}
SIDES=('high','low','rise','fall')
PAIRS=tuple([(g,u,False) for g,u in product(GROUP,OPS)]
            +[(g,u,True) for g,u in product(GROUP[2:],FOCUS)])


def add(group,op,direction,seed):
    a=f'MP{len(DESIGN):04d}'
    DESIGN[a]=dict(arm=a,group=group,utility=op,direction=direction,seed=seed)
    INDEX[group,op,direction,seed]=a


add('reference','none','parent',0)
for g,u,b in PAIRS:
    for side,seed in product(SIDES[2:] if b else SIDES[:2],SEEDS):
        add(g,u,side,seed)
PATHS=tuple(DESIGN)
ONLY=tuple('ONLY_'+a for a in PATHS)
REM=tuple('REM_'+a for a in PATHS)
ARMS=ALL+PATHS+ONLY+REM
REFERENCE={P3:old.P3}
require(len(PAIRS)==252 and len(PATHS)==len(INDEX)==2521 and len(ARMS)==len(set(ARMS))==7627
        and N==19 and len(LEVELS)==8 and len(OPS)==59,'P12 design')


def inventory():
    return dict(arms=list(ARMS),spec=list(DESIGN.values()),seeds=list(SEEDS),host=list(FORMULA),
                choices=[FORMULA[j] for j in KEEP],focus=list(FOCUS),reference=REFERENCE,
                levels=LEVELS.tolist(),moment_tolerance=TOL)


def arm(g,u,positive=True,switch=False,seed=SEEDS[0]):
    return INDEX[g,u,SIDES[(2 if switch else 0)+int(not positive)],seed]


def coins(hashes):
    require(len(hashes)>0 and all(len(h)==64 for h in hashes),'image sha')
    def coin(h,s):
        block=sha256(f'E006.P12|{s}|{h}'.encode('ascii')).digest()
        return (int.from_bytes(block[:8],'big')>>11)*2.**-53
    return np.array([[coin(h,s) for s in SEEDS] for h in hashes])


def nuisance(y):
    require(y.ndim==2 and y.shape[1]==N and np.isfinite(y).all(),'reference answers')
    cut=np.quantile(y,LEVELS,method='linear')
    cdf=(y[:,:,None]<=cut[None,None]).mean(0)
    mu=y.mean(0)
    return np.column_stack((np.ones(N),mu,mu**2,y.var(0),cdf))


def basis(h,g):
    width=(1,2,4,12)[GROUP.index(g)]
    mask=h[:,:width]
    norm=np.linalg.norm(mask,axis=0)
    scaled=mask/np.where(norm>0,norm,1.)
    l,s,_=np.linalg.svd(scaled,full_matrices=False)
    q=l[:,s>s[0]*1.e-11]
    require(1<=q.shape[1]<=width and np.allclose(q.T@q,np.eye(q.shape[1]),rtol=0,atol=1.e-12),
            'invalid projection')
    return q,mask


def distribution(u,q,h):
    """u has shape (images, utility, choice). Return (images, utility, sign, choice)."""
    residual=u-(u@q)@q.T
    empty=np.linalg.norm(residual,axis=-1)<=1.e-9*np.maximum(1.,np.linalg.norm(u,axis=-1))
    p=np.maximum(np.stack((residual,-residual),axis=-2),0.)
    p[empty]=1.
    p/=p.sum(-1,keepdims=True)
    gap=p[:,:,0]-p[:,:,1]
    error=np.max(np.abs(gap@h))
    quality=(gap*u).sum(-1)
    require(np.isfinite(p).all() and (p>=0.).all() and np.max(abs(p.sum(-1)-1.))<1.e-12 and error<=TOL
            and (quality[~empty]>0).all() and (quality[empty]==0).all()
            and np.all((p[:,:,0]*p[:,:,1])[~empty]==0.),'failed conditional moment balance')
    return p


def sample(p,coin):
    """One common uniform value per image and seed. Return global original column indices."""
    require(p.ndim==4 and p.shape[-2:]==(2,N) and coin.ndim==2 and len(coin)==len(p)
            and coin.min()>=0. and coin.max()<1.,'sampling input')
    # Strip zero-mass trailing atoms explicitly. Near one, rounding must never select one.
    c=p.cumsum(-1)
    c/=c[...,-1,None]
    out=np.empty((*p.shape[:-1],coin.shape[1]),np.int16)
    for i,y in enumerate(coin.T):
        selected=(c<=y[:,None,None,None]).sum(-1)
        require(selected.max()<N and (np.take_along_axis(p,selected[...,None],axis=-1)>0).all(),
                'zero probability action')
        out[...,i]=COLS[selected]
    return out


def route(utility,high,coin,y):
    n=len(high)
    require(utility.shape==(n,len(OPS),N) and np.isfinite(utility).all() and high.dtype==bool
            and coin.shape==(n,len(SEEDS)),'selector data')
    H=nuisance(y[:,KEEP])
    probability=np.empty((n,len(GROUP),len(OPS),2,N),np.float64)
    paths=np.full((n,len(PAIRS),2,len(SEEDS)),-1,np.int16)
    for b,g in enumerate(GROUP):
        q,h=basis(H,g)
        p=distribution(utility,q,h)
        probability[:,b]=p
        decisions=sample(p,coin)
        start=b*len(OPS)
        paths[:,start:start+len(OPS)]=decisions
        if b>=2:
            j=len(GROUP)*len(OPS)+(b-2)*len(FOCUS)
            dirs=decisions[:,[OPS.index(a) for a in FOCUS]]
            paths[:,j:j+len(FOCUS)]=np.where(high[:,None,None,None],dirs,dirs[:,:,::-1])
    require((paths>=0).all() and not (paths==HOST[ANCHOR]).any(),'incomplete assignment')
    return paths.reshape(n,-1),probability


def gather(old_scores,choices,shift):
    require(old_scores.shape==(len(choices),len(ALL)) and old_scores.dtype==np.float64
            and choices.shape==shift.shape==(len(old_scores),len(PATHS)) and np.isin(choices,HOST).all()
            and np.isin(choices[:,1:],COLS).all() and np.isfinite(shift).all(),'score indexing')
    raw=np.take_along_axis(old_scores,choices,axis=1)
    scores=np.column_stack((old_scores,raw,old_scores[:,[HOST[ANCHOR]]]+shift,raw-shift))
    require(scores.shape==(len(old_scores),len(ARMS)) and np.isfinite(scores).all(),'scores')
    return scores
