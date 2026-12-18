"""Exact piecewise area, margin, support, and matched deletion diagnostics."""
import itertools
import numpy as np

EPS=1e-12
POINTS=((1,100),(1,40),(1,20),(3,40),(1,10),(1,5))
MARKS=('p01','p025','p05','p075','p10','p20')
WINDOWS=((.01,.1),(.01,.05),(.025,.075),(.05,.1),(.1,.2),(0.,.2),(0.,1.))
AREAS=('a01_10','a01_05','a025_075','a05_10','a10_20','a00_20','a00_100')
NAMES=MARKS+AREAS


def locate(x,p):
    i=int(np.searchsorted(x,p))
    if i>=len(x) or x[i]!=p:
        raise ValueError('absent operating point')
    return i


def spans(x):
    return [(locate(x,a),locate(x,b))for a,b in WINDOWS]


def readout(x,c):
    """Right at each point, then area means. The last two axes are knot and side."""
    values=[c[...,locate(x,n/d),1]for n,d in POINTS]
    for i,j in spans(x):
        area=np.sum(.5*(c[...,i:j,1]+c[...,i+1:j+1,0])*np.diff(x[i:j+1]),axis=-1)
        values.append(area/(x[j]-x[i]))
    return np.stack(values,-1)


def measure(x,y):
    """Infimum in right-closed value convention. Width strictly above the tolerance."""
    lows=[]
    widths=[]
    for i,j in spans(x):
        a=y[...,i:j,1]-EPS
        b=y[...,i+1:j+1,0]-EPS
        lo,hi=np.minimum(a,b),np.maximum(a,b)
        pct=np.divide(hi,hi-lo,out=np.zeros_like(hi),where=(lo<=0)&(hi>0))
        pct[lo>0]=1.
        width=(pct*np.diff(x[i:j+1])).sum(-1)/(x[j]-x[i])
        widths.append(width)
        lows.append(np.minimum(lo.min(-1)+EPS,y[...,j,1]))
    return np.stack(lows,-1),np.stack(widths,-1)


def micro_pairs(scores,y):
    """Independent count of micro-positive versus normal pairs per normal."""
    a=scores[:,y==1]
    b=scores[:,y==0]
    if not a.shape[1]:
        return np.zeros(len(scores))
    def ranks(x,z):
        # Sort values, using stable ties to distinguish lower and upper counts.
        order=np.argsort(np.concatenate((x,z),axis=1),axis=1,kind='stable')
        first=order<x.shape[1]
        return (first.cumsum(axis=1)*(~first)).sum(axis=1)
    return .5*(ranks(b,a)+a.shape[1]*b.shape[1]-ranks(a,b))/b.shape[1]


def deletion(contributions,denom,k):
    """Product axis first. Return the minimum normalized gap and omitted indices."""
    n=len(denom)
    total=contributions.sum(0)
    worst=np.full_like(total,np.inf)
    at=np.full(total.shape+(k,),-1,np.int16)
    for group in itertools.combinations(range(n),k):
        remaining=denom.sum()-sum(denom[j]for j in group)
        if remaining<=0:
            raise ValueError('no remaining micro observation')
        score=(total-sum(contributions[j]for j in group))/remaining
        better=score<worst
        worst[better]=score[better]
        at[better]=group
    return worst,at
