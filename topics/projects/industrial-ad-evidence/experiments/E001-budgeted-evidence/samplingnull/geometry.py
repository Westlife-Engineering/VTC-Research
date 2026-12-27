"""ALIAS1. Controlled RGB changes hidden by one fixed resize operation.

No model, outcome, or object labels enter the construction. Normalize
luminance row by row. Keep only integer edits that preserve every output
channel of the first (horizontal) Pillow pass under both signs. Contrast
coherence while holding each modified source pixel's magnitude fixed.
"""
from functools import lru_cache
import numpy as np
from PIL import Image
from fastpixels.coeff import coefficients, SHIFT, SRC

SIDE = 280
HALF = 12
LENGTH = 32
TEMPLATES = ((514,491,0.),(480,447,.25),(556,575,-.5),(414,525,1.))
CAPS = (16,48)
MODES = ("line","blocks","phase")
SEED = 917036


@lru_cache(maxsize=2)
def kernel(side=SIDE):
    starts, c = coefficients(side)
    w = np.zeros((side,SRC),np.int64)
    for i,(j,v) in enumerate(zip(starts,c,strict=True)):
        stop = min(SRC,j+len(v))
        w[i,j:stop] = v[:stop-j]
    return w


@lru_cache(maxsize=512)
def profiles(cx):
    """Project a thin bright line away from the low-pass response and DC.

    Discrete feasible profiles are tested below, so exact equal pixels
    do not rely on floating point linear algebra or on a tolerance.
    """
    cols = np.arange(cx-HALF,cx+HALF+1)
    w = kernel()
    active = np.flatnonzero((w[:,cols]!=0).any(1))
    local = w[active][:,cols]
    a = np.vstack([local/(1<<SHIFT),np.ones(len(cols))])
    e = np.zeros(len(cols))
    e[HALF] = 1.
    v = e - np.linalg.pinv(a,rcond=1.e-10) @ (a @ e)
    assert v[HALF]>.35
    v /= v[HALF]
    z = np.arange(max(CAPS),0,-1)[:,None] * v
    # Largest remainder rounding to zero sum, with deterministic ties.
    base = np.floor(z).astype(np.int64)
    missing = -base.sum(1)
    assert np.all((missing>=0)&(missing<len(cols)))
    fix = np.argsort(np.argsort(-(z-base),axis=1,kind="stable"),axis=1,kind="stable")
    d = base+(fix<missing[:,None])
    assert np.all(d.sum(1)==0) and np.array_equal(d[:,HALF],np.arange(max(CAPS),0,-1))
    return cols,w[active],d,d@local.T


def feasible(image, cy, cx, slope, cap):
    """Find a common-response pattern for each independent input row."""
    assert image.shape==(SRC,SRC,3) and image.dtype==np.uint8
    y = np.arange(cy-LENGTH//2,cy+LENGTH//2)
    x = cx + np.rint((y-cy)*slope).astype(int)
    assert min(x)>HALF and max(x)<SRC-HALF
    cols = x[:,None]+np.arange(-HALF,HALF+1)
    d = np.zeros_like(cols)
    for center in np.unique(x):
        ii = np.flatnonzero(x==center)
        xx,w,delta,shift = profiles(int(center))
        # No saturation on any channel or sign, including source pixels.
        q = image[y[ii]].astype(np.int64)
        lim = np.minimum(q[:,xx],255-q[:,xx]).min(-1)
        eligible = (np.abs(delta)[None]<=lim[:,None]).all(-1)
        eligible &= delta[None,:,HALF]<=cap
        # Floor after adding half. The signed room around a fixed input
        # rounding bin is min(remainder, scale - 1 - remainder).
        fixed = q.transpose(0,2,1)@w.T + (1<<(SHIFT-1))
        rem = fixed % (1<<SHIFT)
        room = np.minimum(rem,(1<<SHIFT)-1-rem).min(axis=1)
        valid = (np.abs(shift)[None]<=room[:,None]).all(-1)
        possible = eligible & valid
        d[ii] = np.where(possible.any(1)[:,None],delta[possible.argmax(1)],0)
    assert np.all(d.sum(1)==0) and np.all(d[:,HALF]>=0)
    return y,cols,d


def plan(image, template, cap):
    cy,cx,slope = TEMPLATES[template]
    y,cols,d = feasible(image,cy,cx,slope,cap)
    return np.stack((np.broadcast_to(y[:,None],cols.shape),cols,d),axis=0).astype(np.int16)


def signs(template):
    rng = np.random.default_rng([SEED,template])
    block = np.repeat(np.where(np.arange(LENGTH//4)%2,1,-1),4)
    phase = rng.permutation(block)
    return (np.ones(LENGTH,int),block,phase)


def edit(image,patch,template):
    y,x,d = patch.astype(np.int64)
    old = image[y,x].astype(np.int64)
    for sign in signs(template):
        new = old+d[...,None]*sign[:,None,None]
        assert new.min()>=0 and new.max()<=255
        arr = image.copy()
        arr[y,x] = new.astype(np.uint8)
        assert np.array_equal(np.abs(arr[y,x].astype(int)-old),
                              np.broadcast_to(abs(d[...,None]),old.shape))
        yield Image.fromarray(arr)


def resize(image, side):
    return image.resize((side,side),Image.Resampling.BICUBIC)
