"""PC. Make subsequent text attend to different amounts of the same prefix at different depths."""
from contextlib import contextmanager
import torch
from kvreduce.core import answer

BASE = ("full","mean","fold","mass","none")
BANDS = tuple("band"+str(k) for k in range(4))
GRIDS = tuple("step"+str(k) for k in range(4))
METHODS = BASE+BANDS+GRIDS
REMOVED = tuple("drop"+str(k) for k in range(4))
CRITICAL = BASE+BANDS+REMOVED+("center","edges")
RECIPES = {"quartiles":METHODS,"critical":CRITICAL}


def schedule(depth,arm):
    assert depth>0 and depth%4==0
    if arm in BASE:
        return ({"full":196,"mean":49,"fold":49,"mass":49,"none":0}[arm],)*depth
    if arm in REMOVED:
        return tuple(196-w for w in schedule(depth,"band"+arm[-1]))
    if arm in ("front","back"):
        return tuple(196*int((i<depth//2)==(arm=="front")) for i in range(depth))
    if arm in ("center","edges"):
        return tuple(196*int((depth//4<=i<3*depth//4)==(arm=="center")) for i in range(depth))
    assert arm in BANDS+GRIDS
    u = int(arm[-1])
    ix = [(j//(depth//4) if arm in BANDS else j%4)==u for j in range(depth)]
    assert sum(ix)==depth//4
    return tuple(int(z)*196 for z in ix)


def select(cache,pre,widths):
    """Release unused storage. Prefix-only layers cannot keep the full backing allocation."""
    assert len(cache)==len(widths) and set(widths)<={0,196}
    def copy(x,w):
        assert x.shape[2]==pre+196
        return x if w else x[:,:,:pre].clone(memory_format=torch.contiguous_format)
    return tuple(tuple(copy(x,w) for x in kv) for kv,w in zip(cache,widths,strict=True))


def account(cache,pre,widths):
    """Charge all unique storage, including text. Never assume an expanded view owns a cropped allocation."""
    buffers = set()
    size,vis,backing = 0,0,0
    for (a,b),w in zip(cache,widths,strict=True):
        assert a.shape==b.shape and a.shape[2]==pre+w
        for x in (a,b):
            assert x.shape[0]==1 and x.ndim==4 and x.dtype==torch.float16
            size += x.numel()*x.element_size()
            vis += w*x.shape[1]*x.shape[3]*x.element_size()
            s = x.untyped_storage()
            key = (str(x.device),s.data_ptr())
            assert key not in buffers
            buffers.add(key)
            backing += s.nbytes()
    assert backing==size and len(buffers)==len(cache)*2
    return dict(pre=pre,widths=widths,bytes_total=size,bytes_visual=vis,storage=backing,
                row_layers=sum(widths),buffers=len(buffers))


def adapt(mask,pre,front,width,padded):
    """Original instruction/position IDs stay fixed. All suffix queries follow every visual key."""
    assert mask.ndim==4 and mask.shape[1]==1 and mask.shape[3]>pre+front
    assert width in (196,0) and front in (196,0)
    if padded:
        assert front==196
        if width==196:
            return mask
        out = mask.clone()
        out[:,:,:,pre:pre+196] = torch.finfo(mask.dtype).min
        return out
    if width==front:
        return mask
    with_visual = mask.new_zeros((*mask.shape[:-1],width))
    return torch.cat((mask[:,:,:,:pre],with_visual,mask[:,:,:,pre+front:]),-1)


@contextmanager
def route(model,pre,widths,padded):
    """Apply actual per-layer K/V lengths to both suffix prefill and all autoregressive steps."""
    handles = []
    calls = [0]*len(widths)
    front = 196 if padded else widths[0]
    assert len(model.layers)==len(widths)
    def hook(j):
        def enter(module,args,kw):
            old = kw["attention_mask"]
            x = kw["hidden_states"] if "hidden_states" in kw else args[0]
            current = kw["past_key_value"]
            w = widths[j]
            m = adapt(old,pre,front,w,padded)
            assert m.shape[-2]==x.shape[1] and m.shape[-1]==current.get_seq_length(j)+x.shape[1]
            assert current.get_seq_length(j)>=pre+(196 if padded else w)
            kw["attention_mask"] = m
            calls[j] += 1
            return args,kw
        return enter
    try:
        for j,layer in enumerate(model.layers):
            handles.append(layer.self_attn.register_forward_pre_hook(hook(j),with_kwargs=True))
        yield calls
        assert len(set(calls))==1 and calls[0]>0
    finally:
        for h in handles:
            h.remove()


def routed(rd,ts,cache,pre,widths,cap,padded=False):
    with route(rd.e.lm,pre,widths,padded) as calls:
        z = answer(rd,ts,cache,False,cap,variable_width=True)
    assert calls[0]==max(len(t["tokens"]) for t in z)
    return z
