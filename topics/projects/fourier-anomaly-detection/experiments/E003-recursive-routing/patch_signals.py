"""Reference-free comparison fields used only in risk assignment."""
from __future__ import annotations
import numpy as np
import torch
from bank.router import normalize
from ivt.route import Arm,reshape

LAYERS=(8,16,24)
LOCAL=("near","roll","within","self","grid_shift","image_shift","both_shift")
AUX=("gradient","adjacent")
KEYS=tuple(f"{mode}_{layer}" for mode in LOCAL for layer in LAYERS)+AUX


def decoys(nn,n,masked=None):
    """Permute each nominated image and/or its cell without exposing an excluded image."""
    assert nn.shape==(576,) and nn.dtype==torch.long and n>=3
    image=nn//576
    cell=nn%576
    if masked is not None:
        assert 0<=masked<n
        active=n-1
        compact=image-(image>masked).long()
        alternate=(compact+active//2)%active
        alternate=alternate+(alternate>=masked).long()
    else:
        alternate=(image+n//2)%n
    moved=(cell+288)%576
    return {"grid_shift":image*576+moved,"image_shift":alternate*576+cell,"both_shift":alternate*576+moved}


def gradient(rgb):
    """Mean absolute RGB gradient strictly inside each merger cell (no boundary padding)."""
    assert rgb.mode=="RGB"
    with reshape(rgb,Arm("full"),edge=672) as image:
        x=np.asarray(image,dtype=np.float32).reshape(24,28,24,28,3).transpose(0,2,1,3,4)
    # Sum in FP64, so accumulation of the original integer differences is exact.
    first=np.abs(np.diff(x,axis=2)).sum(axis=(2,3,4),dtype=np.float64)
    second=np.abs(np.diff(x,axis=3)).sum(axis=(2,3,4),dtype=np.float64)
    return torch.from_numpy(((first+second)/(2*28*27*3)).astype(np.float32).reshape(-1))


def adjacent(q):
    """Farthest valid 4-neighbor, using a shared edge once for both directions."""
    assert q.shape==(576,3584) and q.dtype==torch.bfloat16
    x=normalize(q).reshape(24,24,-1)
    out=torch.zeros((24,24),dtype=torch.float32,device=q.device)
    for axis in (0,1):
        y=x.transpose(0,axis)
        z=out.transpose(0,axis)
        delta=1.-(y[:-1]*y[1:]).sum(2).clamp_(-1.,1.)
        torch.maximum(z[:-1],delta,out=z[:-1])
        torch.maximum(z[1:],delta,out=z[1:])
    return out.reshape(576)


def self_patch(patches):
    """Minimum over the other 575 cells, then maximum over four patches in this cell."""
    assert patches.shape==(2304,1280) and patches.dtype==torch.bfloat16
    x=normalize(patches)
    sim=(x@x.T).view(576,4,576,4)
    idx=torch.arange(576,device=x.device)
    sim[idx,:,idx,:]=-torch.inf
    best=sim.amax((2,3))
    return (1.-best.clamp_(-1.,1.)).amax(1)


def stack(items):
    assert set(items)==set(KEYS)
    assert all(v.shape==(576,) and v.dtype==torch.float32 for v in items.values())
    stacked=torch.stack([items[key].cpu() for key in KEYS],dim=0).contiguous()
    assert bool(torch.isfinite(stacked).all()) and bool((stacked>=0).all())
    return stacked
