"""All changes of alarms, AUROC and AP for S=T-g B on a fixed set of images.

Entries T and B are finite binary64 constants. Use integer arithmetic for all
comparisons and tied rational roots. Accumulate the resulting metric increments
in extended precision. There is one odd column per root and one even column
per open interval, including both infinite tails.
"""
from fractions import Fraction
from functools import cmp_to_key
from math import gcd, isfinite
from itertools import groupby

import numpy as np

METRICS=('micro_tp','fp','tp','auroc','ap')
REAL=np.longdouble


def integer_rows(a,b):
    """Scale both columns by a common power of two without losing small slopes."""
    vals=[float(x) for x in (*a,*b)]
    if len(a)!=len(b) or not all(map(isfinite,vals)):
        raise ValueError('bad columns')
    coeff=[x.as_integer_ratio() for x in vals]
    scale=max(d for x,d in coeff)
    scaled=[u*(scale//v) for u,v in coeff]
    return list(zip(scaled[:len(a)],scaled[len(a):],strict=True))


def signed_key(s,t):
    if t<0:
        s,t=-s,-t
    d=gcd(s,t)
    return s//d,t//d


def compare(u,v):
    # 'sort' uses only the sign of this exact integer.
    return u[1]*v[2]-v[1]*u[2]


def ordered(items):
    # The float is only the initial bucket. Equal floats can hide different real knots.
    # Integer true division is monotone for these finite ratios on CPython.
    items.sort(key=lambda v:v[0])
    k=0
    while k<len(items):
        stop=k+1
        if stop==len(items) or items[stop][0]!=items[k][0]:
            yield items[k],None
        else:
            while stop<len(items) and items[stop][0]==items[k][0]:
                stop+=1
            part=sorted(items[k:stop],key=cmp_to_key(compare))
            for key,chunk in groupby(part,key=lambda v:signed_key(v[1],v[2])):
                group=list(chunk)
                yield group[0],group
        k=stop


def alarm(a,b,cal,rank):
    """For one query, count calibration values strictly below it.

    At an exact tie, all leaving votes are already gone and entering votes are
    still absent. Store only changes of the thresholded result.
    """
    votes=0
    items=[]
    for s,t in cal:
        diff=b-t
        value=a-s
        if diff==0:
            votes+=int(value>0)
        else:
            votes+=int(diff>0)
            n,d=(value,diff) if diff>0 else (-value,-diff)
            items.append((n/d,n,d,diff>0))
    initial=int(votes>=rank)
    changes=[]
    current=initial
    for first,chunk in ordered(items):
        if chunk is None:
            leave,count=first[3],1
        else:
            leave,count=sum(v[3] for v in chunk),len(chunk)
        at=votes-leave
        votes=at+count-leave
        equal,after=int(at>=rank),int(votes>=rank)
        if current!=equal or equal!=after:
            changes.append((signed_key(first[1],first[2]),equal-current,after-equal))
        current=after
    return initial,changes


def ranking(a,b,test):
    """Contribution of one positive to twice the AUC numerator and the AP sum.

    Precision at its rank uses every score >= this positive, including equal
    positives. Tied negatives contribute 1/2 pair to AUROC.
    """
    above=positive=twice=0
    items=[]
    for s,t,gold,_ in test:
        diff=t-b
        value=s-a
        if diff==0:
            above+=int(value>=0)
            positive+=int(value>=0 and gold)
            twice+=int(not gold)*(2 if value<0 else int(value==0))
        else:
            above+=int(diff>0)
            positive+=int(diff>0 and gold)
            twice+=2*int(diff<0 and not gold)
            n,d=(value,diff) if diff>0 else (-value,-diff)
            items.append((n/d,n,d,diff>0,gold))
    precision=REAL(positive)/above
    init=twice,precision
    changes=[]
    for first,chunk in ordered(items):
        enter=ep=leave=lp=0
        for x in chunk or (first,):
            if x[3]:
                leave+=1
                lp+=int(x[4])
            else:
                enter+=1
                ep+=int(x[4])
        at=REAL(positive+ep)/(above+enter)
        positive+=ep-lp
        above+=enter-leave
        after=REAL(positive)/above
        delta=(leave-lp)-(enter-ep)
        if delta or at!=precision or after!=at:
            changes.append((signed_key(first[1],first[2]),delta,at-precision,after-at))
        precision=after
    return init,changes


def sweep(groups):
    """groups is an iterable of (calibration pairs, labelled test tuples) per product."""
    base=np.zeros(5,dtype=REAL)
    events={}
    def delta(key):
        if key not in events:
            events[key]=np.zeros((2,5),dtype=REAL)
        return events[key]
    groups=list(groups)
    if not groups:
        raise ValueError('groups')
    for cal,test in groups:
        rank=(95*len(cal)+99)//100
        npos=sum(int(r[2]) for r in test)
        nneg=len(test)-npos
        if not (rank and npos and nneg):
            raise ValueError('empty stratum')
        au=REAL(1)/(2*npos*nneg*len(groups))
        ap=REAL(1)/(npos*len(groups))
        for a,b,y,small in test:
            if small and not y:
                raise ValueError('invalid micro target')
            init,flips=alarm(a,b,cal,rank)
            dest=2 if y else 1
            base[dest]+=init
            if small:
                base[0]+=init
            for key,on,off in flips:
                d=delta(key)
                d[0,dest]+=on
                d[1,dest]+=off
                if small:
                    d[0,0]+=on
                    d[1,0]+=off
            if y:
                (twice,prec),changes=ranking(a,b,test)
                base[3]+=twice*au
                base[4]+=prec*ap
                for key,gain,on,off in changes:
                    d=delta(key)
                    d[:,3]+=gain*au
                    d[0,4]+=on*ap
                    d[1,4]+=off*ap
    keys=sorted(events,key=lambda r:r[0]/r[1])
    if any(a*d>=c*b for (a,b),(c,d) in zip(keys,keys[1:])):
        keys=sorted(keys,key=lambda r:Fraction(*r))
    # Guard all adjacent comparisons, including distinct ratios rounded into the same bucket.
    if not all(a*d<c*b for (a,b),(c,d) in zip(keys,keys[1:])):
        raise ArithmeticError('non-increasing roots')
    state=np.empty((2*len(keys)+1,5),dtype=REAL)
    state[0]=base
    for j,r in enumerate(keys):
        state[2*j+1:2*j+3]=events[r]
    np.cumsum(state,axis=0,out=state)
    return keys,np.asarray(state,dtype=np.float64)


def column(keys,value):
    """Locate a rational parameter, preserving isolated tie results."""
    v=Fraction(value)
    a,b=v.numerator,v.denominator
    lo,hi=0,len(keys)
    while lo<hi:
        j=(lo+hi)//2
        n,d=keys[j]
        if n*b<a*d:
            lo=j+1
        elif n*b>a*d:
            hi=j
        else:
            return 2*j+1
    return 2*lo


def segment(keys,i,j):
    """Closed/open interval for a consecutive slice i..j of positions, inclusive."""
    if not 0<=i<=j<=2*len(keys):
        raise IndexError((i,j))
    a=keys[(i-1)//2] if i else None
    b=keys[j//2] if j<2*len(keys) else None
    return dict(left=str(Fraction(*a)) if a else '-inf',right=str(Fraction(*b)) if b else '+inf',
                low=float(Fraction(*a)) if a else '',high=float(Fraction(*b)) if b else '',
                include_left=i%2,include_right=j%2,point=int(i==j and i%2==1))
