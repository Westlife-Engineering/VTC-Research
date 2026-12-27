"""ALIAS3a. Pair both signs and choose sites only by reference RGB headroom."""
from functools import lru_cache
from itertools import product
import numpy as np
from PIL import Image
from samplingnull.geometry import HALF,LENGTH,SIDE,SEED,SHIFT,kernel,profiles

CAPS3 = (24,48)
PLANS = tuple(product(range(4),CAPS3))
SLOPES = (0.,.5,-.5,0.)
KINDS = ("constant","halves","blocks","scramble")
MODES3 = tuple(k+s for k in KINDS for s in ("+","-"))


def lines(cy,cx,slope):
    y = np.arange(cy-LENGTH//2,cy+LENGTH//2)
    x = cx + np.rint((y-cy)*slope).astype(int)
    return y,x


def candidates(site):
    """Distinct regions, same grid of candidate centers for all products."""
    cy,cx = divmod(site,2)
    starts = np.arange(192,496,32)
    return product(starts+352*cy,starts+352*cx)


def choose(references):
    """Maximize usable two-sided source code range among normal references.

    The score does not depend on model features, real anomaly labels, or
    the image to be modified. In a tie prefer the more central candidate.
    """
    ref = np.stack([np.asarray(v) for v in references])
    assert ref.shape==(8,1024,1024,3)
    space = np.minimum(ref,255-ref).min(-1)
    sites = []
    for i,slope in enumerate(SLOPES):
        def score(y,x):
            iy,ix = lines(y,x,slope)
            q = space[:,iy[:,None],ix[:,None]+np.arange(-4,5)].astype(float)
            q = q.min(-1)
            return float(np.minimum(q,64.).mean()),float((q>=48).mean()),-int((y-512)**2+(x-512)**2)
        y,x = max(candidates(i),key=lambda a:score(*a))
        sites.append((int(y),int(x),slope,*score(y,x)))
    return sites


def signs3(site):
    rng = np.random.default_rng([SEED,3,site])
    v = np.ones(LENGTH,dtype=int)
    half = np.where(np.arange(LENGTH)<LENGTH//2,1,-1)
    block = np.where((np.arange(LENGTH)//4)%2,-1,1)
    mixed = rng.permutation(half)
    return np.stack([u for q in (v,half,block,mixed) for u in (q,-q)])


@lru_cache(maxsize=384)
def library(center):
    """Use exact one-unit transfers between off-center taps.

    Rank profiles of a given center intensity by the residual response of
    the horizontal filter. The source edit always has zero channel sum.
    The fixed-point test on the actual source row is decisive.
    """
    xx,w,d,h = profiles(int(center))
    off = np.delete(np.arange(d.shape[1]),HALF)
    i,j = np.meshgrid(off,off,indexing="ij")
    keep = (i!=j)
    i = np.r_[0,i[keep]]
    j = np.r_[0,j[keep]]
    basis = np.eye(len(xx),dtype=np.int64)
    pairs = basis[i]-basis[j]
    ws = w[:,xx].T
    residual = h[:,None,:]+(ws[i]-ws[j])[None]
    # Minimize the sum of channel-wise perturbations with a weak
    # penalty on large individual filter coefficients.
    a = abs(residual)
    priority = a.sum(2)+2*a.max(2)
    index = np.argsort(priority,axis=1,kind="stable")[:,:24]
    index = np.hstack([index,np.zeros((len(index),1),int)])
    edits = (d[:,None,:]+pairs[index]).reshape(-1,len(xx))
    assert (edits.sum(1)==0).all() and (edits[:,HALF]>0).all()
    return xx,w,edits,edits@ws


def generate(image,where,cap):
    cy,cx,slope = where[:3]
    y,x = lines(cy,cx,slope)
    cols = x[:,None]+np.arange(-HALF,HALF+1)
    d = np.zeros_like(cols)
    for center in np.unique(x):
        ii = np.flatnonzero(x==center)
        xx,w,delta,shift = library(int(center))
        q = image[y[ii]].astype(np.int64)
        lim = np.minimum(q[:,xx],255-q[:,xx]).min(-1)
        eligible = (np.abs(delta)[None]<=lim[:,None]).all(-1)
        eligible &= delta[None,:,HALF]<=cap
        fixed = q.transpose(0,2,1)@w.T + (1<<(SHIFT-1))
        rem = fixed % (1<<SHIFT)
        room = np.minimum(rem,(1<<SHIFT)-1-rem).min(axis=1)
        valid = (np.abs(shift)[None]<=room[:,None]).all(-1)
        possible = eligible & valid
        d[ii] = np.where(possible.any(1)[:,None],delta[possible.argmax(1)],0)
    assert np.all(d.sum(1)==0) and np.all(d[:,HALF]>=0)
    return np.stack((np.broadcast_to(y[:,None],cols.shape),cols,d),axis=0).astype(np.int16)


def signed_images(image,patch,site):
    y,x,d = patch.astype(int)
    base = image[y,x].astype(int)
    for name,sign in zip(MODES3,signs3(site),strict=True):
        data = base+(d*sign[:,None])[...,None]
        assert data.min()>=0 and data.max()<=255
        assert np.array_equal(np.abs(data-base),np.broadcast_to(abs(d[...,None]),base.shape))
        a = image.copy()
        a[y,x] = data.astype(np.uint8)
        yield name,Image.fromarray(a)
