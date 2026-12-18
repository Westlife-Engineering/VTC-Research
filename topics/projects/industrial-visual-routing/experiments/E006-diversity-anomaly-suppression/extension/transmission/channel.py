"""P13. Maximize the response ordering induced by a discrete choice of formula."""
from itertools import product
from pathlib import Path
import sys
import numpy as np
from common6 import ALL, R, require

DIR=Path(__file__).resolve().parent
RUN=R/'extension/transmission'
OUT=DIR/'results'
sys.path.insert(0,str(DIR.parent/'elastic'))
import response_scale as prior
from response_scale import m, FORMULA, HOST, ANCHOR

SIGNALS=('MS1339','MS0025','MS0580','MS0924','MS0965','MS1266','MS0630','MS0047')
T=(-64.,-16.,-8.,-4.,-2.,-1.,-.5,0.,.25,.5,.75,1.,1.125,1.25,1.375,1.5,
   1.625,1.75,1.875,2.,2.125,2.25,2.375,2.5,2.75,3.,3.5,4.,5.,6.,8.,16.,64.)
MODES=('H','U','G','J','S','U4','Min4')
BINS={'H':2,'U':2,'G':2,'J':2,'S':2,'U4':4,'Min4':4}
SEEN={}
P3='TR0000'
DESIGN={P3:dict(arm=P3,group='previous',signal=m.P3,mode='P3',threshold=2.,levels=0)}
for u,mode,t in product(SIGNALS,MODES,T):
    arm=f'TR{len(DESIGN):04d}'
    DESIGN[arm]=dict(arm=arm,group='switch',signal=u,mode=mode,threshold=t,levels=BINS[mode])
    SEEN[u,mode,t]=arm
PATHS=tuple(DESIGN)
ONLY=tuple('ONLY_'+a for a in PATHS)
REM=tuple('REM_'+a for a in PATHS)
ARMS=ALL+PATHS+ONLY+REM
REFERENCE={P3:prior.REFERENCE[prior.P3]}
CHECKS={P3:prior.P3}
for (u,mode,t),a in SEEN.items():
    if mode in ('H','U') and (u,t,0.,.5 if mode=='H' else 0.) in prior.SEEN:
        CHECKS[a]=prior.lookup(u,t,0.,.5 if mode=='H' else 0.)
GRID=np.indices((len(FORMULA),)*4,dtype=np.int16).reshape(4,-1)
require(len(T)==33 and m.P3==SIGNALS[0] and len(FORMULA)==20 and len(SEEN)==1848
        and len(set(ARMS))==len(ARMS),'P13 identity')


def inventory():
    return dict(paths=list(DESIGN.values()),arms=list(ARMS),T=list(T),signals=list(SIGNALS),
                modes=BINS,checks=CHECKS,previous=P3,formula=list(FORMULA),step=.75)


def contrasts(y):
    """Unnormalized sign sums are integers. Row is the higher risk endpoint."""
    n,k=y.shape
    require(n>=3 and np.isfinite(y).all(),'reference matrix')
    # For reference i, compare its responses with every other reference j.
    outgoing=np.zeros((n,k,k),dtype=np.int64)
    diag=np.sign(y[:,:,None]-y[:,None,:]).astype(np.int64)
    for i,s in enumerate(y):
        outgoing[i]=np.sign(s[None,:,None]-y[:,None,:]).sum(0,dtype=np.int64)-diag[i]
    counts=outgoing.sum(0)
    require(np.array_equal(counts,-counts.T),'pair symmetry')
    G=counts/(2.*n*(n-1))
    deleted=(counts[None]-outgoing+outgoing.transpose(0,2,1))/(2.*(n-1)*(n-2))
    se=np.sqrt((n-1)/n*np.square(deleted-G).sum(0))
    return counts,G,se,diag.sum(0)/(2.*n)


def four(counts,grid=GRID):
    """The lexicographically first low-to-high tuple wins exact ties."""
    n=counts.shape[0]
    require(counts.shape==(n,n) and grid.shape==(4,n**4) and np.issubdtype(counts.dtype,np.integer),
            'ordered tuples')
    score=np.zeros(grid.shape[1],np.int64)
    floor=np.full_like(score,np.iinfo(np.int64).max)
    for b in range(1,4):
        for a in range(b):
            diff=counts[grid[b],grid[a]]
            score+=(b-a)*diff
            np.minimum(floor,diff,out=floor)
    best=score.argmax()
    valid=np.flatnonzero(floor==floor.max())
    robust=valid[score[valid].argmax()]
    return grid[:,best].copy(),grid[:,robust].copy()


def endpoints(y):
    require(y.shape[1]==len(FORMULA) and len(y)>=12,'normal data')
    mu,sd=y.mean(0),y.std(0)
    counts,G,se,S=contrasts(y)
    def pair(loss):
        # order by low index then high index
        lo,hi=np.unravel_index(loss.T.argmax(),loss.shape)
        return np.asarray([lo,hi],np.int16)
    def extremes(v):
        return np.asarray([v.argmin(),v.argmax()],np.int16)
    high,robust=four(counts)
    policies=dict(H=extremes(mu+.5*sd),U=extremes(mu),G=pair(G),
                  J=pair(G-2.*se),S=pair(S),U4=high,Min4=robust)
    require(tuple(policies)==MODES and all(len(a)==BINS[k] for k,a in policies.items()),'endpoint shape')
    return policies,mu,sd,G,se,S


def events(z,levels):
    """Increasing t crosses a boundary just after equality. Keep FP64 arithmetic explicit."""
    require(np.isfinite(z).all() and z.ndim==1 and levels in (2,4),'bad signal')
    return z[:,None] if levels==2 else np.column_stack((z+.75,z,z-.75))


def levels_for(z,levels,t):
    return (events(z,levels)[:,:,None]>=t).sum(axis=1)


def route(features,y,old):
    require(np.isfinite(features).all() and features.shape==(len(old),len(m.PATHS))
            and old.shape==(len(features),) and np.isin(old,HOST).all(),'signal or parent')
    policies,mu,_,_,_,_=endpoints(y)
    routed=np.empty((len(features),len(PATHS)),np.int16)
    inverse=np.full(len(ALL),-1)
    inverse[HOST]=np.arange(len(HOST))
    routed[:,0]=inverse[old]
    for key in SIGNALS:
        z=features[:,m.PATHS.index(key)]
        idx={k:levels_for(z,k,np.asarray(T)) for k in (2,4)}
        for mode in MODES:
            first=PATHS.index(SEEN[key,mode,T[0]])
            routed[:,first:first+len(T)]=policies[mode][idx[BINS[mode]]]
    return HOST[routed].astype(np.int16),mu[routed]-mu[ANCHOR]


def gather(old,choices,shift):
    require(old.shape==(len(choices),len(ALL)) and old.dtype==np.float64 and np.isfinite(old).all()
            and shift.shape==choices.shape==(len(old),len(PATHS)) and np.isin(choices,HOST).all()
            and np.isfinite(shift).all(),'P13 input')
    actual=np.take_along_axis(old,choices,axis=1)
    result=np.column_stack((old,actual,old[:,[ALL.index('AP192')]]+shift,actual-shift))
    require(result.shape==(len(old),len(ARMS)) and np.isfinite(result).all(),'readout')
    return result
