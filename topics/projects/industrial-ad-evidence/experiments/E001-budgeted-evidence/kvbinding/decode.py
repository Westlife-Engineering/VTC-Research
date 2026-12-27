"""NR decoder adapted from kvreduce.core.answer to decode 98 visual rows with log(2) bias."""
import math
import torch
from transformers import DynamicCache
from attentionqa.mass import bias


def mask(pad,n,pre,k,weighted):
    assert k==98 and n>0 and n<=pad.shape[-1]-pre-k
    a=bias("mean",pre,k,pad,torch.half)[:,:,-n:,:]
    if weighted:
        # Every queried row is in the text suffix and sees all visual rows.
        a[...,pre:pre+k]=math.log(2.)
    return a


def answer(rd,ts,state,weighted,cap=10):
    e = rd.e
    device = e.device
    pre, = {t["prefix"] for t in ts}
    b = len(ts)
    front = state[0][0].shape[2]
    k = front-pre
    sizes = [t["text"]-pre for t in ts]
    assert k==98 and min(sizes)>0 and all(t["n"]==196 for t in ts)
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
    out = e.lm(inputs_embeds=vector,position_ids=pos,attention_mask=mask(pad,L,pre,k,weighted),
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
                   attention_mask=mask(pad,1,pre,k,weighted),
                   past_key_values=out.past_key_values,use_cache=True)
        z = e.model.lm_head(out.last_hidden_state[:,-1].to(rd.head)).float()
    return [dict(scores=s,tokens=p,raw=e.tokenizer.decode(p,skip_special_tokens=True),
                 stop="eos" if p[-1] in rd.stops else "cap") for s,p in zip(first,paths,strict=True)]
