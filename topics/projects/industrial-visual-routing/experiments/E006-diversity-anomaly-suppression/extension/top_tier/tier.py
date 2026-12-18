"""P20b. Restrict four-way agreement to a single band, with reference-matched controls."""
from pathlib import Path
from itertools import product
import sys

import numpy as np
from common6 import ALL,R,require

DIR=Path(__file__).resolve().parent
OUT=DIR/'results'
RUN=R/'extension/top_tier'
sys.path[:0]=[str(DIR.parent),str(DIR.parent/'consensus'),str(DIR.parent/'split_width')]
import votes as old
from votes import FORMULA,HOST,ANCHOR,T,m,SIGNALS,L4

SOURCE=('MS1339','mean')
GAP=(-2.**20,-4.,-1.,-.25,0.,.25,1.,4.,2.**20)
P3='TT0000'
DESIGN={P3:dict(arm=P3,signal=m.P3,mode='P3',rule='previous',threshold=2.,gap='')}
CHECKS={P3:old.P3}
SEEN={}


def add(s,k,t,rule,gap=''):
    a=f'TT{len(DESIGN):04d}'
    SEEN[s,k,t,rule,gap]=a
    DESIGN[a]=dict(arm=a,signal=s,mode=k,rule=rule,threshold=t,gap=gap)
    if rule=='base':
        CHECKS[a]=old.SEEN[s,k,t]


for sig,mode,threshold in product((*SOURCE,'minimum'),L4,T):
    add(sig,mode,threshold,'base')
    if sig!='minimum':
        for how in ('top','lower'):
            add(sig,mode,threshold,how)
        for g in GAP:
            for how in ('cap','matched'):
                add(sig,mode,threshold,how,g)
PATHS=tuple(DESIGN)
ONLY=tuple('ONLY_'+a for a in PATHS)
REM=tuple('REM_'+a for a in PATHS)
ARMS=ALL+PATHS+ONLY+REM
REFERENCE={P3:old.REFERENCE[old.P3]}
require(len(ARMS)==len(set(ARMS))==8581 and len(PATHS)==2839 and len(CHECKS)==199
        and len(SEEN)==2838,'bad P20b inventory')


def inventory():
    return dict(paths=list(DESIGN.values()),arms=list(ARMS),checks=CHECKS,endpoints=list(FORMULA),
                signals=list(SIGNALS),levels=list(T),gaps=list(GAP),previous=P3)


def key(s,k,t,rule='base',g=''):
    return SEEN[s,k,t,rule,g]


def fields(z):
    require(z.ndim==2 and z.shape[1]==4 and z.dtype==np.float64 and np.isfinite(z).all(),'signal matrix')
    return {'MS1339':z[:,0],'mean':z.mean(1),'minimum':z.min(1)}


def control(scores,top,target):
    """Lower-boundary order statistic. Split no ties. With no normal demotion keep the original."""
    require(top.dtype==target.dtype==bool and scores.shape==top.shape==target.shape
            and not (target&~top).any(),'reference frequency')
    n=int(top.sum())
    drop=n-int(target.sum())
    if not drop:
        return None
    return np.sort(scores[top])[drop-1]


def interventions(x,y):
    """Map test or calibration fields x, using only reference fields y for the scalar placebo."""
    z,n=fields(x),fields(y)
    require(len(y)>=12,'short reference')
    values={}
    index=np.array(T)
    rank={s:old.prior.levels_for(v,4,index).astype(np.int8) for s,v in z.items()}
    stats={}
    for s in (*SOURCE,'minimum'):
        for j,t in enumerate(T):
            base=rank[s][:,j]
            values[s,t,'base','']=base
            if s=='minimum':
                continue
            lower=rank['minimum'][:,j]
            require((lower<=base).all(),'veto raised level')
            top=base==3
            values[s,t,'top','']=np.where(top,lower,base)
            values[s,t,'lower','']=np.where(~top,lower,base)
            normal=n[s]-.75>=t
            for g in GAP:
                ok=z['minimum']-.75>=t-g
                accepted=normal&(n['minimum']-.75>=t-g)
                cut=control(n[s],normal,accepted)
                same=normal if cut is None else (normal&(n[s]>cut))
                yes=top if cut is None else top&(z[s]>cut)
                cap=np.where(top&~ok,2,base)
                match=np.where(top&~yes,2,base)
                require(same.sum()<=accepted.sum() and (not g==0. or
                        np.array_equal(cap==3,lower==3)),'tier consistency')
                values[s,t,'cap',g]=cap
                values[s,t,'matched',g]=match
                stats[s,t,g]=dict(normal_n=len(y),normal_top=int(normal.sum()),
                       normal_pass=int(accepted.sum()),normal_match=int(same.sum()),
                       rank_cut='' if cut is None else float(cut),normal_ties=int(accepted.sum()-same.sum()))
    return values,stats


def route(z,y,ref,old_path):
    require(len(ref)==len(y) and y.shape[1]==len(FORMULA) and np.isfinite(y).all()
            and old_path.shape==(len(z),) and np.isin(old_path,HOST).all(),'endpoint inputs')
    book,mu,*_=old.prior.endpoints(y)
    levels,_=interventions(z,ref)
    inv=np.full(len(ALL),-1)
    inv[HOST]=np.arange(len(HOST))
    idx=np.column_stack([inv[old_path]]+[book[k][levels[s,t,r,g]] for s,k,t,r,g in SEEN])
    require(idx.shape==(len(z),len(PATHS)) and idx.min()>=0 and idx.max()<len(HOST),'route shape')
    return HOST[idx].astype(np.int16),mu[idx]-mu[ANCHOR]


def gather(scores,choices,shift):
    require(scores.shape==(len(choices),len(ALL)) and scores.dtype==np.float64 and np.isfinite(scores).all()
            and shift.shape==choices.shape==(len(scores),len(PATHS)) and np.isin(choices,HOST).all()
            and np.isfinite(shift).all(),'P20b gather')
    actual=np.take_along_axis(scores,choices,axis=1)
    return np.column_stack((scores,actual,scores[:,[ALL.index('AP192')]]+shift,actual-shift))
