"""PM. A decoder can change image keys without reconstructing any of its written prefix."""
from itertools import product
import re
import torch
from transformers import DynamicCache

POLICIES = tuple("".join(xs) for xs in product("FM",repeat=3))
WIDTH = dict(F=196,M=49,K=49,O=0)
SINGLE = ("FFF","FFK","FFO","KKK","KKF","KFF","OOO","OOF","OFF")
# Trigger on a complete field name, never peek at the coordinates or the reference answer.
FIELD = re.compile(r',\s*"bbox_2d"\s*:?\s*\[?\s*$')


def stage(text):
    return int(bool(FIELD.search(text)))


def replace(cache,source,pre,old,new,audit):
    """Keep every prompt and generated text key and value, including those before the image."""
    history = cache.to_legacy_cache()
    assert len(history)==len(source) and cache.get_seq_length()>pre+old
    size = cache.get_seq_length()-old+new
    def splice(x,y):
        assert x.shape[2]==size-new+old and y.shape[2]==pre+new
        z = torch.cat((x[:,:,:pre],y[:,:,pre:],x[:,:,pre+old:]),dim=2)
        if audit:
            assert torch.equal(x[:,:,:pre],z[:,:,:pre])
            assert torch.equal(x[:,:,pre+old:],z[:,:,pre+new:])
            assert torch.equal(y[:,:,pre:],z[:,:,pre:pre+new])
        return z
    out = tuple(tuple(splice(x,y) for x,y in zip(layer,bank,strict=True))
                for layer,bank in zip(history,source,strict=True))
    fresh = DynamicCache.from_legacy_cache(out)
    assert fresh.get_seq_length()==size
    return fresh


def write(rd,t,banks,policy,cap,check=False):
    assert len(policy)==3 and set(policy)<=set(banks)
    e = rd.e
    pre,n = t["prefix"],t["n"]
    assert n==196 and int(t["ids"][0,pre+n])==151653
    words = t["text"]-pre
    pos = t["pos"][:,:,pre+n:]
    last = pos[:,:,-1:]
    assert pos.shape==(3,1,words) and (last==last[0]).all()
    cur = policy[0]
    cache = DynamicCache.from_legacy_cache(banks[cur])
    ops = [0]*3
    tokens,swaps = [],[]
    triggered = None
    for j in range(cap):
        if j:
            if triggered is None and stage(e.tokenizer.decode(tokens,skip_special_tokens=True)):
                triggered = j
            part = 2 if triggered is not None else 1
            goal = policy[part]
            if goal!=cur:
                cache = replace(cache,banks[goal],pre,WIDTH[cur],WIDTH[goal],check)
                swaps.append(j)
                cur = goal
            feed = dict(input_ids=nxt[:,None].to(e.device),position_ids=last+j)
        else:
            part = 0
            feed = dict(inputs_embeds=t["after"],position_ids=pos)
        length = t["text"]+WIDTH[cur]+j
        amount = 1 if j else words
        assert cache.get_seq_length()+amount==length
        ops[part] += WIDTH[cur]*amount
        mask = t["mask"].new_ones((1,length))
        out = e.lm(**feed,attention_mask=mask,past_key_values=cache,use_cache=True)
        cache = out.past_key_values
        assert cache.get_seq_length()==length
        z = e.model.lm_head(out.last_hidden_state[:,-1].to(rd.head)).float()
        assert torch.isfinite(z).all()
        nxt = z.argmax(-1)
        tokens.append(int(nxt.item()))
        if tokens[-1] in rd.stops:
            break
    assert WIDTH[policy[0]]*words==ops[0]
    stop = triggered if triggered is not None else len(tokens)
    assert ops==[n*WIDTH[k] for n,k in zip((words,stop-1,len(tokens)-stop),policy,strict=True)]
    return dict(tokens=tokens,raw=e.tokenizer.decode(tokens,skip_special_tokens=True),
                stop="eos" if tokens[-1] in rd.stops else "cap",trigger=triggered,swaps=swaps,work=ops)


def check_prefix(arms):
    # The last emitted token of the common prefix hasn't yet been consumed by the LM.
    for p,ans in arms.items():
        ref = arms[p[:2]+p[1]]
        k = ref["trigger"]
        assert ans["trigger"]==k
        assert ans["tokens"][:k]==ref["tokens"][:k]
        assert ans["tokens"][0]==arms[p[0]*3]["tokens"][0]
        if k is not None:
            assert k>1 and k<len(ans["tokens"])
        trace = ([1] if p[0]!=p[1] and len(ans["tokens"])>1 else [])+(
                [k] if p[1]!=p[2] and k is not None else [])
        assert ans["swaps"]==trace
