"""Equal original-image pixels for every two-center report."""
from functools import lru_cache
from math import ceil,sqrt
import numpy as np


def key(y,x,n,j):
    # Twice the squared-distance scale uses integer centers throughout.
    cy,cx=divmod(int(j),n)
    d2=((2*y+1)*n-(2*cy+1)*1024)**2 + ((2*x+1)*n-(2*cx+1)*1024)**2
    return (d2<<20) + (y<<10) + x


@lru_cache(maxsize=8)
def square(maximum):
    # At least a sqrt(A) by sqrt(A) square in the inward quadrant is
    # closer than any excluded pixel. Include an extra pixel for rounding.
    m=ceil(sqrt(maximum))
    assert m<=512
    radius=ceil(sqrt(2)*(m+1))+2
    u=np.arange(-radius,radius+1,dtype=np.int64)
    return np.repeat(u,len(u)),np.tile(u,len(u))


def pixel_set(ix,n,maximum):
    """Return the first maximum pixels in distance,raster order."""
    # At n<=1023 the squared numerator times 2^20 plus its raster
    # tiebreaker fits signed int64 even between opposite corners.
    assert len(ix)==2 and 0<=min(ix)<=max(ix)<n*n<=1023**2 and maximum>0
    dy,dx=square(maximum)
    pieces=[]
    for k,j in enumerate(ix):
        y0,x0=divmod(int(j),n)
        y=dy+(2*y0+1)*1024//(2*n)
        x=dx+(2*x0+1)*1024//(2*n)
        inside=(y>=0)&(y<1024)&(x>=0)&(x<1024)
        y,x=y[inside],x[inside]
        a=key(y,x,n,j)
        b=key(y,x,n,ix[1-k])
        pieces.append(a[a<b] if k else a[a<=b])
    costs=np.concatenate(pieces)
    keep=np.partition(costs,maximum-1)[:maximum]
    ids=np.sort(keep)&((1<<20)-1)
    assert len(np.unique(ids))==maximum
    return ids


def covered(ix,n,mask,budgets):
    ids=pixel_set(ix,n,max(budgets))
    # The mask is never used to choose centers, support or ordering.
    hits=np.isin(ids,mask,assume_unique=True)
    return hits.cumsum()[np.asarray(budgets)-1]
