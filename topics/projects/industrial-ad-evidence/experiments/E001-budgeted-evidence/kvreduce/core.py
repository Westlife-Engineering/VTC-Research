"""NR. Compress only the reusable visual part of each layer's attention cache."""
import torch
from transformers import DynamicCache

from attentionqa.mass import bias,group_indices


def order(device,repeated):
    if repeated:
        return torch.arange(196,device=device).reshape(49,4)
    return group_indices(device)


def condense(t,pre,repeat,which):
    """Keys already carry their actual three-axis rotations; no re-rotation of the mean."""
    b,h,n,d = t.shape
    assert n==pre+196 and b==1
    idx = order(t.device,repeat)
    groups = t[:,:,pre:][:,:,idx,:]
    if which=="mean":
        v = groups.float().mean(3).to(t.dtype)
    elif which=="first":
        v = groups[:,:,:,0]
    elif which=="last":
        v = groups[:,:,:,-1]
    else:
        raise ValueError(which)
    out = torch.cat((t[:,:,:pre],v),dim=2)
    assert out.shape==(1,h,pre+49,d)
    return out


def compact(cache,pre,repeat,which="mean"):
    return tuple(tuple(condense(x,pre,repeat,which) for x in layer) for layer in cache)


def expand(cache,pre):
    def four(x):
        assert x.shape[2]==pre+49
        return torch.cat([x[:,:,:pre],x[:,:,pre:].repeat_interleave(4,dim=2)],dim=2)
    return tuple(tuple(four(x) for x in layer) for layer in cache)


def storage(cache,pre):
    data = {}
    logical = 0
    keys = 0
    span = cache[0][0].shape[2]
    for kv in cache:
        assert len(kv)==2
        for x in kv:
            assert x.ndim==4 and x.shape[0]==1 and x.shape[2]==span and x.dtype==torch.float16
            logical += x.numel()*x.element_size()
            keys += (span-pre)*x.shape[1]*x.shape[3]*x.element_size()
            s = x.untyped_storage()
            data[(str(x.device),s.data_ptr())] = s.nbytes()
    return dict(layers=len(cache),pre=pre,k=span-pre,all_bytes=logical,visual_bytes=keys,
                storage=sum(data.values()),buffers=len(data))


def mask(pad,n,pre,k,weighted):
    assert not weighted or k==49
    assert n>0 and n<=pad.shape[-1]-pre-k
    # In this branch every query is after the visual prefix. Every decode step
    # sees the same key bias. This does not change the cached vectors.
    a = bias("post" if weighted else "mean",pre,k,pad,torch.half)
    return a[:,:,-n:,:]


def answer(rd,ts,state,weighted,cap=10,plain=False,variable_width=False):
    e = rd.e
    device = e.device
    pre, = {t["prefix"] for t in ts}
    b = len(ts)
    front = state[0][0].shape[2]
    k = front-pre
    sizes = [t["text"]-pre for t in ts]
    assert k in ((0,49,196) if variable_width else (49,196)) and min(sizes)>0 and all(t["n"]==196 for t in ts)
    assert variable_width or all(x.shape[2]==front for layer in state for x in layer)
    assert not (plain and weighted)
    L = max(sizes)
    vector = ts[0]["after"].new_zeros((b,L,e.width))
    pos = torch.zeros((3,b,L),device=device,dtype=torch.long)
    pad = torch.ones((b,front+L),device=device,dtype=torch.long)
    for i,(t,n) in enumerate(zip(ts,sizes,strict=True)):
        vector[i,:n] = t["after"][0]
        pos[:,i,:n] = t["pos"][:,0,pre+196:]
        pad[i,front+n:] = 0
        assert torch.equal(t["ids"][:,:pre+196],ts[0]["ids"][:,:pre+196])
        assert int(t["ids"][0,pre+196])==151653
    idx = torch.arange(b,device=device)
    seq = torch.as_tensor(sizes,device=device)-1
    last = pos[:,idx,seq].unsqueeze(-1)
    assert torch.equal(last,last[0:1].expand_as(last))
    batch = tuple(tuple(x.expand(b,-1,-1,-1) for x in kv) for kv in state)
    cache = DynamicCache.from_legacy_cache(batch)
    assert cache.get_seq_length()==front
    out = e.lm(inputs_embeds=vector,position_ids=pos,attention_mask=pad if plain else mask(pad,L,pre,k,weighted),
               past_key_values=cache,use_cache=True)
    y = out.last_hidden_state
    z = e.model.lm_head(y[idx.to(y.device),seq.to(y.device)].to(rd.head)).float()
    first = z[:,rd.letter].tolist()
    paths = [[] for _ in ts]
    done = set()
    for i in range(cap):
        assert torch.isfinite(z).all() and out.past_key_values.get_seq_length()==pad.shape[1]
        nxt = z.argmax(-1)
        for j,u in enumerate(nxt.tolist()):
            if j not in done:
                paths[j].append(u)
                if u in rd.stops:
                    done.add(j)
        if len(done)==b or i==cap-1:
            break
        pad = torch.cat([pad,pad.new_ones((b,1))],dim=1)
        out = e.lm(input_ids=nxt.to(device)[:,None],position_ids=last+i+1,
                   attention_mask=pad if plain else mask(pad,1,pre,k,weighted),
                   past_key_values=out.past_key_values,use_cache=True)
        z = e.model.lm_head(out.last_hidden_state[:,-1].to(rd.head)).float()
    return [dict(scores=s,tokens=p,raw=e.tokenizer.decode(p,skip_special_tokens=True),
                 stop="eos" if p[-1] in rd.stops else "cap") for s,p in zip(first,paths,strict=True)]


def discrepancy(y,z):
    return dict(n=len(y),seq=sum(t["tokens"]==v["tokens"] for t,v in zip(y,z,strict=True)),
                first=sum(t["tokens"][0]==v["tokens"][0] for t,v in zip(y,z,strict=True)),
                max_error=max(abs(a-b) for t,v in zip(y,z,strict=True)
                              for a,b in zip(t["scores"],v["scores"],strict=True)))
