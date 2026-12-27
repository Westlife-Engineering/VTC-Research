"""MV01. Add multiplicity to causally visible image keys, in sequence order."""
import math

import torch


MODES = ("mean","post","visual","both")
ARMS = ("full",) + tuple(prefix+mode for prefix in ("","tight_") for mode in MODES)


def bias(mode, prefix, k, pad, dtype):
    assert mode in MODES or mode == "full"
    b,n=pad.shape
    assert prefix>0 and k>0 and prefix+k<n
    x=torch.arange(n,device=pad.device)
    at=(x>=prefix)&(x<prefix+k)
    src = (at if mode in ("visual","both") else torch.zeros_like(at))
    if mode in ("post","both"):
        src = src | (x>=prefix+k)
    valid=pad.bool()
    visible=(x[None,:]<=x[:,None])[None] & valid[:,None,:]
    weight=(src[:,None]&at[None,:])[None] & visible & valid[:,:,None]
    out=torch.zeros((b,1,n,n),device=pad.device,dtype=dtype)
    out.masked_fill_(weight[:,None],math.log(4))
    out.masked_fill_(~visible[:,None],torch.finfo(dtype).min)
    return out


def audit_mask(a,mode,prefix,k,pad):
    # Independent row counts for the causal triangle before/within/after the image.
    x=torch.arange(pad.size(1),device=pad.device)
    assert torch.equal(pad.bool(),x[None,:]<pad.sum(-1)[:,None])
    w=a[:,0]
    low=torch.finfo(a.dtype).min
    assert torch.equal(w!=low,(x[None,:]<=x[:,None])[None]&pad.bool()[:,None,:])
    nonzero=(w>0)
    assert (w[nonzero]==math.log(4)).all() and ((w==low)|(w>=0)).all()
    assert not nonzero[:,:,:prefix].any() and not nonzero[:,:,prefix+k:].any()
    count=torch.zeros_like(pad)
    if mode in ("visual","both"):
        count[:,prefix:prefix+k]=torch.arange(1,k+1,device=pad.device)
    if mode in ("post","both"):
        count[:,prefix+k:]=pad[:,prefix+k:]*k
    assert torch.equal(nonzero.sum(-1),count)
