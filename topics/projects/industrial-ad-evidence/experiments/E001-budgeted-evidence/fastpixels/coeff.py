"""Finite-support cubic low-pass filter for the fixed RGB scaling contract."""
import math
from functools import lru_cache
import numpy as np

SIDES=(280,336,392,504,588,672,784,896)
# Extra sizes evaluated by DINO27. The default benchmark list stays fixed.
INTERIOR=tuple(x for x in range(392,785,28) if x not in SIDES)
ACCEPTED=SIDES+INTERIOR
SRC=1024
SHIFT=22


def cubic(t):
    x=abs(t)
    if x<1.:
        return (1.5*x-2.5)*x*x+1.
    if x<2.:
        return -0.5*(((x-5.)*x+8.)*x-4.)
    return 0.


@lru_cache(maxsize=32)
def coefficients(side):
    if side not in ACCEPTED:
        raise ValueError("unsupported output size")
    step=SRC/side
    inv=1./step
    radius=2.*step
    taps=math.ceil(2.*radius)
    starts=np.zeros(side,np.int32)
    coeff=np.zeros((side,taps),np.int32)
    for i in range(side):
        center=(i+.5)*step
        start=max(0,int(center-radius+.5))
        stop=min(SRC,int(center+radius+.5))
        assert 0<=start<stop<=SRC and stop-start<=taps
        starts[i]=start
        w=[cubic((k-center+.5)*inv) for k in range(start,stop)]
        total=0.
        for value in w:
            total+=value
        assert total>0.
        for j,value in enumerate(w):
            scale=value/total*(1<<SHIFT)
            coeff[i,j]=int(scale+(.5 if scale>=0. else -.5))
    # Include the half-unit bias in a conservative accumulator bound.
    assert int(np.abs(coeff.astype(np.int64)).sum(1).max())*255+(1<<(SHIFT-1))<2**31
    return starts,coeff


def cpu(image,side):
    """Independent array implementation for validation only."""
    assert image.dtype==np.uint8 and image.shape==(SRC,SRC,3)
    starts,w=coefficients(side)
    def axis(a):
        acc=np.full((side,*a.shape[1:]),1<<(SHIFT-1),np.int32)
        for j in range(w.shape[1]):
            acc+=a[np.minimum(starts+j,SRC-1)]*w[:,j,None,None]
        return np.clip(acc>>SHIFT,0,255).astype(np.uint8)
    return axis(axis(image.swapaxes(0,1)).swapaxes(0,1))
