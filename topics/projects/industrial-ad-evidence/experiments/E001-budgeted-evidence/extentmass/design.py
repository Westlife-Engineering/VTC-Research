"""PI. Change one image's contribution to attention at fixed coordinates and word order."""
from contextlib import contextmanager
import math
import torch

from pairingqa.run_pair import compress

KINDS = ("twin","cancel","boost","read","prefix","split","balance")
ARMS = ("mean",)+tuple(a+str(j) for a in KINDS for j in (0,1))


def pack(t,sc,which,kind):
    assert kind in (*KINDS,"mean")
    real = kind in ("split","balance")
    duplicate = kind in ("twin","cancel")
    choices = [dict(p,held=p["choices"]["split" if real and i==which else "mean"])
               for i,p in enumerate(sc)]
    b = compress(t,choices,"held")
    ix = b["keep"]
    first,end = t["ix"][which,0],t["ix"][which,-1]
    if duplicate:
        select = (ix>=first)&(ix<=end)
        counts = 1+select.long()
        perm = torch.arange(len(ix),device=ix.device).repeat_interleave(counts)
        ix = ix[perm]
        assert torch.equal(perm[torch.cat([torch.ones(1,dtype=torch.bool,device=ix.device),perm[1:]!=perm[:-1]])],
                           torch.arange(b["text"],device=ix.device))
        b = dict(bare=b["bare"][:,perm],pos=b["pos"][:,:,perm],mask=b["mask"][:,perm],keep=ix,text=len(ix))
    target = (ix>=first)&(ix<=end)
    where = torch.where(target)[0]
    raw = ix[where]-first
    tile = (raw//28)*7+(raw%14)//2
    multiplicity = 2 if real or duplicate else 1
    assert len(where)==49*multiplicity and torch.equal(torch.bincount(tile),torch.full_like(tile[:49],multiplicity))
    assert b["text"]==t["text"]+49+len(where)
    groups = torch.full_like(ix,-1)
    groups[where] = tile
    last_vis = int(torch.where(ix<=t["ix"][1,-1])[0][-1])
    if duplicate:
        assert torch.equal(b["bare"][:,where[::2]],b["bare"][:,where[1::2]])
        assert torch.equal(b["pos"][:,:,where[::2]],b["pos"][:,:,where[1::2]])
    visual = ((ix>=t["ix"][0,0])&(ix<=t["ix"][0,-1]))|((ix>=t["ix"][1,0])&(ix<=t["ix"][1,-1]))
    assert int(visual.sum())==len(where)+49 and torch.all(visual[where])
    return dict(b,groups=groups,last_visual=last_vis,visual=visual)


def matrix(kind,labels,last,pad,n,dtype,visual=None):
    """For each row and each repeated key, count copies visible so far, including the diagonal."""
    B,L = pad.shape
    assert n in (L,1) and labels.shape[0]==B and labels.shape[1]<=L
    src = torch.arange(L,device=labels.device)
    q = src[-n:].view(1,n,1)
    k = src.view(1,1,L)
    idx = torch.nn.functional.pad(labels,(0,L-labels.shape[-1]),value=-1)
    image = idx>=0
    assert torch.all(last<pad.sum(1))
    bias = torch.zeros(B,n,L,device=pad.device,dtype=dtype)
    if kind in ("cancel","balance"):
        assert torch.all(image.sum(1)==98)
        # Each tile is visible twice from its later occurrence onward.
        second = torch.full((B,50),-1,device=idx.device,dtype=torch.long)
        second.scatter_reduce_(1,idx+1,src.expand(B,L),reduce="amax")
        late = torch.gather(second,1,idx+1)
        choose = (q>=late[:,None,:])&image[:,None,:]
        bias.masked_fill_(choose,-math.log(2))
    elif kind in ("own","other","separator"):
        assert visual.shape==labels.shape and visual.dtype==torch.bool
        both = torch.nn.functional.pad(visual,(0,L-visual.shape[-1]),value=False)
        assert not (image&~both).any()
        active = {"own":image,"other":both&~image,"separator":~both}[kind]
        rows = active[:,-n:,None]&(q<=last[:,None,None])
        bias.masked_fill_(rows&image[:,None,:],math.log(2))
    elif kind in ("boost","read","prefix"):
        rows = (q>last[:,None,None]) if kind=="read" else (
               (q<=last[:,None,None]) if kind=="prefix" else torch.ones_like(q,dtype=torch.bool))
        bias.masked_fill_(rows&image[:,None,:],math.log(2))
    else:
        assert kind in ("mean","twin","split")
    blocked = (k>q)|~pad.bool()[:,None,:]
    bias.masked_fill_(blocked,torch.finfo(dtype).min)
    out = torch.empty(B,1,n,((L+7)//8)*8,dtype=dtype,device=labels.device)
    z = out[:,:,:,:L]
    z.copy_(bias[:,None])
    return z


@contextmanager
def weighted(e,batch,kind):
    calls = []
    labels = torch.nn.utils.rnn.pad_sequence([b["groups"] for b in batch],batch_first=True,padding_value=-1)
    visual = torch.nn.utils.rnn.pad_sequence([b["visual"] for b in batch],batch_first=True,padding_value=False)
    last = torch.tensor([b["last_visual"] for b in batch],device=labels.device)
    def apply(module,args,kw):
        assert not args and kw["use_cache"]
        pad = kw["attention_mask"]
        assert pad.ndim==2 and pad.shape[1]==labels.shape[1]+len(calls)
        if calls:
            assert kw["input_ids"].shape==(pad.shape[0],1)
            assert kw["past_key_values"].get_seq_length()==pad.shape[1]-1
        else:
            assert kw["inputs_embeds"].shape[:2]==pad.shape and not kw.get("past_key_values")
        n = 1 if calls else pad.shape[1]
        kw["attention_mask"] = matrix(kind,labels,last,pad,n,torch.half,visual)
        calls.append(n)
        return args,kw
    handle = e.lm.register_forward_pre_hook(apply,with_kwargs=True)
    try:
        yield calls
    finally:
        handle.remove()
