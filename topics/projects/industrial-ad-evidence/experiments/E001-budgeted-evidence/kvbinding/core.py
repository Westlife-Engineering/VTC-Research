"""NW01. Alter rotated visual keys and values only after causal prefix prefill."""
from kvreduce.core import order

MODES = {
    "intact": ("raw", "raw"), "joint": (3,3),
    "k": ("avg", "raw"), "kv": ("avg", "avg"), "v": ("raw", "avg"),
    "diagonal": ("raw",3), "across": ("raw",1), "down": ("raw",2)
}
SOURCES = ("full","repeat")


def edit(x,pre,idx,mode):
    assert x.ndim==4 and x.size(2)==pre+196
    if mode=="raw":
        return x
    out=x.clone()
    src=x[:,:,pre:]
    if mode=="avg":
        groups=src[:,:,idx,:]
        fill=groups.float().mean(dim=3,keepdim=True).to(src.dtype).expand_as(groups)
    else:
        assert mode in (1,2,3)
        # Pixel order TL, TR, BL, BR. Shift 3 swaps both diagonals.
        fill=src[:,:,idx[:,[j^mode for j in range(4)]]]
    out[:,:,idx+pre,:]=fill
    return out


def transform(states,pre,repeated,name):
    ops=MODES[name]
    index={k.device:None for k,v in states}
    for device in index:
        index[device]=order(device,repeated)
    return tuple(tuple(edit(t,pre,index[t.device],op) for t,op in zip(kv,ops,strict=True))
                 for kv in states)
