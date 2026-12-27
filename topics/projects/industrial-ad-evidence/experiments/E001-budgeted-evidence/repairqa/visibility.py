"""NQ03. Exact position-preserving text controls and explicit causal masks through decode."""
from contextlib import contextmanager
import torch

from attentionqa.mass import bias
from repairqa.isolate import PLAIN

START,END=151652,151653


def strip(v,t,kind):
    assert kind in PLAIN
    i=v["prefix"]-1
    stop=i+v["n"]+1
    assert int(v["ids"][0,i])==START and int(v["ids"][0,stop])==END
    ids=torch.cat([v["ids"][:,:i],v["ids"][:,stop+1:]],1)
    assert torch.equal(ids,t["ids"])
    pos=t["pos"]
    gap=v["pos"][:,:,stop+1:]-pos[:,:,i:]
    assert (gap==16).all() and torch.equal(pos[:,:,:i],v["pos"][:,:,:i])
    if kind.startswith("marks"):
        ids=torch.cat((v["ids"][:,:i+1],v["ids"][:,stop:]),1)
        data=torch.cat((v["before"],v["after"]),1)
        assert torch.equal(data[:,:i],t["bare"][:,:i]) and torch.equal(data[:,i+2:],t["bare"][:,i:])
        pos=torch.cat((v["pos"][:,:,:i+1],v["pos"][:,:,stop:]),2)
        if kind=="marks2":
            pos=pos.clone()
            pos[:,:,i+1:]-=14
            assert (pos==torch.arange(ids.shape[1],device=ids.device)).all()
    else:
        data=t["bare"]
        pos=pos.clone()
        pos[:,:,i:]+={"text":0,"gap2":2,"gap16":16}[kind]
    assert ids.shape==data.shape[:2] and pos.shape[1:]==ids.shape
    return dict(ids=ids,bare=data,pos=pos,mask=torch.ones_like(ids),text=ids.shape[-1],n=0)


def mask4(mode,pre,k,pad,decode):
    # Index pre+k is the first post-vision query, i.e. vision_end itself.
    start=pre+k
    assert 0<pre<start<pad.shape[-1]
    a=bias("full",pre,k,pad,torch.float16)
    if mode=="open":
        pass
    elif mode=="sealed":
        a[:,:,start:,pre:start]=-torch.inf
    elif mode=="only_end":
        a[:,:,start+1:,pre:start]=-torch.inf
    elif mode=="skip_end":
        a[:,:,start:start+1,pre:start]=-torch.inf
    elif mode=="sealed_all":
        a[:,:,start+1:,pre-1:start+1]=-torch.inf
        a[:,:,start:start+1,pre:start]=-torch.inf
    else:
        raise ValueError(mode)
    return a[:,:,-1:,:] if decode else a


@contextmanager
def visibility(e,mode,pre,k):
    lengths=[]
    def hook(module,args,kw):
        assert not args and kw.get("use_cache")
        pad=kw["attention_mask"]
        length=pad.shape[-1]
        cache=kw.get("past_key_values")
        if lengths:
            assert kw["input_ids"].shape==(len(pad),1)
            assert length==lengths[-1]+1 and cache.get_seq_length()==length-1
        else:
            assert kw["inputs_embeds"].shape[:2]==pad.shape and cache is None
        kw["attention_mask"]=mask4(mode,pre,k,pad,bool(lengths))
        lengths.append(length)
        return args,kw
    handle=e.lm.register_forward_pre_hook(hook,with_kwargs=True)
    try:
        yield lengths
    finally:
        handle.remove()
