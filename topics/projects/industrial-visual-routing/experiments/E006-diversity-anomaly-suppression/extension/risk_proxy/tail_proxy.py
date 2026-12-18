"""One 192-row response. Choose endpoints from ranked leave-one-out normal references."""
from pathlib import Path
import sys
from itertools import product
import numpy as np

from common6 import ALL,R,require
DIR=Path(__file__).resolve().parent
RUN=R/'extension/risk_proxy'
OUT=DIR/'results'
sys.path[:0]=[str(DIR.parent),str(DIR.parent/'transmission')]
import channel as parent
from channel import FORMULA,HOST,ANCHOR,m

SIGNALS=('MS1339','MS0025','MS0924','MS1266')
T=(-64.,-4.,-1.,0.,.5,1.,1.25,1.5,1.75,2.,2.25,2.5,3.,4.,6.,16.,64.)
TAIL=(.125,.25,.5)
# (fraction of cross-group objective, within-group weight, direction, fixed branch)
MODE={'H':(0.,0.,1,''),'G':(0.,0.,1,'')}
MODE.update(dict(shrink=(.0625,0.,1,''),quarter=(.25,0.,1,''),half=(.5,0.,1,''),
        cross=(1.,0.,1,''),weak=(1.,.0625,1,''),mix=(1.,.25,1,''),balanced=(1.,1.,1,''),
        within=(1.,4.,1,''),reverse=(1.,0.,-1,''),high_only=(1.,0.,1,'low'),low_only=(1.,0.,1,'high'),
        centered=(1.,0.,1,'')))
TEMP=tuple([(k,0.) for k in ('H','G')]+[(k,q) for q in TAIL for k in tuple(MODE)[2:]])
GROUPS=tuple((s,k,q) for s in SIGNALS for k,q in TEMP)
P3='PX0000'
DESIGN={P3:dict(arm=P3,signal=m.P3,mode='P3',tail=0.,threshold=2.,rho=0.,eta=0.,direction=1,fixed='')}
SEEN={}
CHECKS={P3:parent.P3}
for s,k,q in GROUPS:
    rho,eta,direction,fixed=MODE[k]
    for t in T:
        arm=f'PX{len(DESIGN):04}'
        DESIGN[arm]=dict(arm=arm,signal=s,mode=k,tail=q,threshold=t,rho=rho,eta=eta,direction=direction,fixed=fixed)
        SEEN[s,k,q,t]=arm
        if k in ('H','G'):
            CHECKS[arm]=parent.SEEN[s,k,t]
PATHS=tuple(DESIGN)
ONLY=tuple('ONLY_'+a for a in PATHS)
REM=tuple('REM_'+a for a in PATHS)
ARMS=ALL+PATHS+ONLY+REM
REFERENCE={P3:parent.REFERENCE[parent.P3]}
require(len(DESIGN)==2585 and len(CHECKS)==137 and len(ARMS)==7819 and len(set(ARMS))==7819,'design')


def inventory():
    return dict(arms=list(DESIGN.values()),levels=list(T),signals=list(SIGNALS),formulas=list(FORMULA),
                checks=CHECKS,anchor=int(ANCHOR),response=list(ARMS))


def mass(z,q):
    z=np.asarray(z)
    n=len(z)
    require(n>=3 and z.shape==(n,) and np.isfinite(z).all() and 0<q<1,'normal tails')
    k=int(np.ceil(q*n))
    require(0<k<n,'empty tail')
    above=(z[None,:]>z[:,None]).sum(1)
    ties=(z[None,:]==z[:,None]).sum(1)
    w=np.clip((k-above)/ties,0.,1.)
    require(abs(w.sum()-k)<1.e-10,'tail mass')
    return w


def evidence(scores):
    n,a=scores.shape
    require(np.isfinite(scores).all() and n>=3 and a>=2,'reference scores')
    delta=np.sign(scores[:,None,:,None]-scores[None,:,None,:]).astype(np.int8)
    i=np.arange(n)
    delta[i,i]=0
    g=delta.sum(axis=(0,1))/(2.*n*(n-1))
    return delta,g


def objective(z,q,delta):
    n=len(z)
    # Only one tie block can be fractional. Give each membership a common
    # integer denominator so all weighted comparison counts are exact.
    denom=int((z==np.sort(z)[-int(np.ceil(q*n))]).sum())
    high=np.rint(mass(z,q)*denom).astype(np.int64)
    low=denom-high
    weights=high[:,None]*low[None,:]
    np.fill_diagonal(weights,0)
    require(weights.sum()>0 and delta.shape[:2]==(n,n),'ordered reference pairs')
    cross=np.einsum('ij,ijkl->kl',weights,delta)/(2.*weights.sum())
    equal=np.diagonal(delta,axis1=-2,axis2=-1)
    def within(w):
        pairs=(z[:,None]>z[None,:])*w[:,None]*w[None,:]
        return np.einsum('ij,ijk->k',pairs,equal)/(2.*pairs.sum()) if pairs.sum() else np.zeros(delta.shape[2])
    return cross,within(high),within(low)


def choose_pair(a,anchor,fixed):
    require(a.ndim==2 and a.shape[0]==a.shape[1] and np.isfinite(a).all(),'pair score')
    # Return the pair in low, high order. Resolve tied values by low first, then high.
    if fixed=='low':
        return anchor,int(a[:,anchor].argmax())
    if fixed=='high':
        return int(a[anchor].argmax()),anchor
    require(not fixed,'anchor')
    return tuple(map(int,np.unravel_index(a.T.argmax(),a.T.shape)))


def fit(y,reference,diagnostics=False):
    delta,global_gap=evidence(y)
    mu=y.mean(0)
    centered=evidence(y-mu)[0]
    pos=mu+.5*y.std(0)
    table=[]
    stats=[]
    n=len(y)
    for j,s in enumerate(SIGNALS):
        z=reference[:,j]
        previous=None
        for k,q in TEMP:
            rho,eta,direction,fixed=MODE[k]
            if not q:
                pair=(int(pos.argmin()),int(pos.argmax())) if k=='H' else choose_pair(global_gap,ANCHOR,'')
                cross=global_gap
                hh=ll=np.zeros(len(pos))
                score=global_gap
            else:
                if (q,direction,k=='centered')!=previous:
                    cross,hh,ll=objective(z*direction,q,centered if k=='centered' else delta)
                    previous=(q,direction,k=='centered')
                score=(1.-rho)*global_gap+rho*cross+eta*(hh[:,None]+ll[None,:])*.5
                pair=choose_pair(score,ANCHOR,fixed)
            table.append(pair)
            if diagnostics:
                l,h=pair
                stats.append(dict(signal=s,mode=k,tail=q,n=n,high_n=int(np.ceil(n*q)),
                    low=FORMULA[l],high=FORMULA[h],same=int(l==h),shift=mu[h]-mu[l],
                    overall=global_gap[h,l],cross=cross[h,l] if q else '',
                    within_high=hh[h] if q else '',within_low=ll[l] if q else '',
                    criterion=score[h,l] if k!='H' else pos[h]-pos[l]))
    return np.asarray(table,np.int16),stats


def route(z,y,reference,old):
    n=len(z)
    require(z.shape==(n,len(SIGNALS)) and reference.shape==(len(y),len(SIGNALS))
            and np.isfinite(z).all() and np.isfinite(reference).all() and
            old.shape==(n,) and np.isin(old,HOST).all(),'covariates')
    pairs,_=fit(y,reference)
    high=(z[:,:,None]>=np.array(T))
    choice=np.where(high[:,:,None,:],pairs[:,1].reshape(1,len(SIGNALS),-1,1),
                    pairs[:,0].reshape(1,len(SIGNALS),-1,1)).reshape(n,-1)
    loc=np.full(len(ALL),-1)
    loc[HOST]=np.arange(len(HOST))
    out=np.column_stack((loc[old],choice))
    mu=y.mean(0)
    return HOST[out].astype(np.int16),mu[out]-mu[ANCHOR]


def gather(old,choices,shift):
    require(old.shape==(len(choices),len(ALL)) and old.dtype==np.float64 and np.isfinite(old).all()
            and shift.shape==choices.shape==(len(old),len(PATHS)) and np.isin(choices,HOST).all()
            and np.isfinite(shift).all(),'proxy inputs')
    actual=np.take_along_axis(old,choices,axis=1)
    result=np.column_stack((old,actual,old[:,[ALL.index('AP192')]]+shift,actual-shift))
    require(result.shape==(len(old),len(ARMS)) and np.isfinite(result).all(),'Finiteness')
    return result
