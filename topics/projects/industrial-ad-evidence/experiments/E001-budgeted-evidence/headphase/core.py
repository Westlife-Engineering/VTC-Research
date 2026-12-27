"""PO. Per-layer per-KV-head selection on the already rotated cache."""
from functools import lru_cache

import torch

ARMS = ("full","mean",*(f"{a}{s}" for a in "ABC" for s in range(4)))


@lru_cache(None)
def indices(side, heads, arm, layer, device):
    assert side%2==0 and heads%4==0 and arm in ARMS[2:]
    offset = int(arm[1])
    if arm[0]=="C":
        offset += layer
    phase = (offset + torch.arange(heads,device=device)*int(arm[0]=="B"))%4
    # Row-major cells; the gather address is shared by K and V.
    upper_left = torch.arange(side*side,device=device).view(side,side)[::2,::2].reshape(-1)
    return upper_left[None,:]+(phase//2*side + phase%2)[:,None]


def select(cache, pre, side, arm):
    assert arm in ARMS
    if arm=="full":
        return cache
    def reduce(t,i):
        b,h,n,d = t.shape
        assert b==1 and n==pre+side**2
        x = t[:,:,pre:]
        if arm=="mean":
            y = x.reshape(b,h,side//2,2,side//2,2,d).float().mean((3,5)).flatten(2,3).to(x.dtype)
        else:
            ix = indices(side,h,arm,i if arm[0]=="C" else 0,t.device)
            y = torch.gather(x,2,ix[None,:,:,None].expand(b,h,-1,d))
        return torch.cat((t[:,:,:pre],y),2)
    return tuple(tuple(reduce(t,i) for t in kv) for i,kv in enumerate(cache))


def duplicate(cache,pre):
    return tuple(tuple(torch.cat((t[:,:,:pre],t[:,:,pre:].repeat_interleave(4,dim=2)),2)
                       for t in kv) for kv in cache)


def account(cache,pre,depth,heads,rows):
    assert len(cache)==depth
    stores = {}
    for kv in cache:
        assert len(kv)==2
        for t in kv:
            assert t.shape==(1,heads,pre+rows,128) and t.dtype==torch.float16
            st = t.untyped_storage()
            stores[(t.device,st.data_ptr())] = st.nbytes()
    width = depth*heads*128*2*2
    assert len(stores)==2*depth and sum(stores.values())==width*(pre+rows)
    return dict(pre=pre,rows=rows,depth=depth,kv_heads=heads,bytes_visual=width*rows,
                bytes_storage=sum(stores.values()))
