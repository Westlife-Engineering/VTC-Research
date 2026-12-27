"""ALIAS4. Interventions at the observed 784 RGB, before normalization.

All comparisons preserve the 784x784 input dimensions and exact per-pixel
quantization at the detector. Crossed residuals are diagnostic composites.
Only native observations descend unchanged from ALIAS3 images.
"""
import numpy as np
from PIL import Image
from samplingnull.geometry import resize
from samplingnull.tower import HIGH,EDGE

DOMAINS = ("scale","crop","blur")
TESTS = (("scale","scale","native"),("crop","crop","native"),("blur","blur","native"),
         ("crop","blur","native"),("blur","crop","native"),
         ("scale","scale","l2"),("blur","blur","l2"),
         ("scale","scale","common"),("blur","blur","common"))
EDITS = ("constant","scramble")


def render(rgb):
    scaled = resize(rgb,HIGH)
    inside = lambda im:np.asarray(im.crop((EDGE,EDGE,EDGE+HIGH,EDGE+HIGH)))
    return dict(scale=np.asarray(scaled),crop=inside(rgb),blur=inside(resize(scaled,1024)))


def energy(resid):
    return np.sum(resid.astype(np.int64)**2,axis=(-3,-2,-1))


def reduce_energy(delta,target):
    """Closest available signed, uniformly attenuated RGB energy.

    Move amplitudes from 0 toward the original integer code differences.
    Each unit step k-1 to k occurs at (k-.5)/magnitude. Deterministically
    split simultaneous steps in raster order and keep the nearest total.
    Absolute energy mismatch cannot exceed the largest changed magnitude.
    """
    i = np.flatnonzero(delta)
    old = delta.ravel()[i].astype(int)
    energy0 = old@old
    assert 0<=target<=energy0
    if target==energy0:
        return delta.copy()
    mag = abs(old)
    locus = np.repeat(np.arange(len(old)),mag)
    steps = np.arange(len(locus))+1-np.repeat(np.cumsum(mag)-mag,mag)
    order = np.argsort((steps-.5)/mag[locus],kind="stable")
    amounts = np.r_[0,(2*steps[order]-1).cumsum()]
    k = abs(amounts-target).argmin()
    new = np.bincount(locus[order[:k]],minlength=len(old))*np.sign(old)
    assert (abs(new)<=mag).all() and abs(new@new-target)<=mag.max()
    out = np.zeros_like(delta)
    out.reshape(-1)[i]=new
    assert energy(out)==new@new
    return out


def changes(clean,variants):
    assert len(variants)==2
    diffs = {domain:np.stack([r[domain].astype(np.int16)-clean[domain] for r in variants])
             for domain in DOMAINS}
    for bg,res,method in TESTS:
        delta = diffs[res]
        if method=="common":
            delta = np.minimum(abs(delta[0]),abs(delta[1]))[None]*np.sign(delta)
            assert np.array_equal(abs(delta[0]),abs(delta[1]))
        elif method=="l2":
            target = energy(delta).min()
            delta = np.stack([reduce_energy(r,target) for r in delta])
        elif method!="native":
            raise ValueError(method)
        image = clean[bg][None]+delta
        clipped = ((image<0)|(image>255)).sum((1,2,3))
        if bg==res:
            assert not clipped.any()
        output = image.clip(0,255).astype(np.uint8)
        if bg==res and method=="native":
            assert all(np.array_equal(a,v[bg]) for a,v in zip(output,variants,strict=True))
        effect = output.astype(np.int16)-clean[bg][None]
        yield bg,res,method,output,energy(effect),clipped
