"""K7. Expose one of two whole query-image KV streams to each text reader.

The live prefill always starts from the original packed image. Only the 24
columns read by post-image rows can change. The text cache stays live and
only those same 24 columns can be changed in the cache handed to generation.
"""
from contextlib import contextmanager

import torch

from . import lm as engine
from .config import VISION_END
from .inc_label_inputs import require
from .runlog import tensor_digest

ARMS = tuple(format(i, "03b") for i in range(8))
SLOT = slice(81, 105)
LAYERS = 28


def boundaries(pack):
    """Four half-open boundaries. Keep every delimiter and intervening newline."""
    first, last = int(pack.option_rows[0]), int(pack.option_rows[-1])
    n = pack.embeds.size(1)
    require(pack.ref_rows.tolist()==list(range(15,79)) and pack.query_rows.tolist()==list(range(81,105))
            and int(pack.input_ids[0, int(pack.input_ids.size(1))-n+105])==VISION_END
            and 105<=int(pack.stem_rows[0])<=int(pack.stem_rows[-1])<first<last<pack.pred_row==n-1,
            "expected J8 SS reader layout")
    return [105,first,last+1,n]


def route(stock, other, bounds, arm):
    """stock and other use the same live text queries, keys and values."""
    require(arm in ARMS and stock.shape==other.shape and stock.size(1)==bounds[-1]
            and bounds[0]==SLOT.stop and all(i<j for i,j in zip(bounds,bounds[1:])), "reader ranges")
    spans = [slice(a,b) for a,b in zip(bounds,bounds[1:])]
    out = torch.cat([stock[:,:bounds[0]]] +
                    [(stock if bit=="1" else other)[:,s] for bit,s in zip(arm,spans)],1)
    # Independently count where the actual result differs from each source.
    counts = []
    for a,b in ((stock,other),(out,stock),(out,other)):
        changed = (a!=b).flatten(2).any(2)[0]
        counts.append(torch.stack([changed[s].sum() for s in spans]))
    return out, torch.stack(counts)


def query_cache(past,n):
    """Copy just the two operand blocks at all layers, without retaining the full cache."""
    blocks = []
    for k,v in past:
        require(k.shape==v.shape==(1,4,n,128) and k.dtype==v.dtype==torch.bfloat16,
                "unexpected decoder cache")
        blocks.extend([k[:,:,SLOT],v[:,:,SLOT]])
    require(len(blocks)==2*LAYERS, "incomplete decoder cache")
    return torch.stack(blocks).unflatten(0,(LAYERS,2))


def digest_pair(x):
    return [tensor_digest(x[:,j]) for j in range(2)]


def verify_counts(counts,arm,bounds):
    require(len(counts)==LAYERS, "wrong layer count")
    sizes = [b-a for a,b in zip(bounds,bounds[1:])]
    for effect,vs_live,vs_donor in counts:
        require(len(effect)==3 and all(type(x) is int and 0<=x<=n for x,n in zip(effect,sizes))
                and vs_live==[x if bit=="0" else 0 for bit,x in zip(arm,effect)]
                and vs_donor==[x if bit=="1" else 0 for bit,x in zip(arm,effect)],
                "wrong text source or changed rows")


@contextmanager
def capture(lm,pack):
    """Ordinary donor answer. The hook observes the returned cache only."""
    state = {}
    checks = []

    def inspect(module,args,output):
        kv = query_cache(output.past_key_values, pack.embeds.size(1)+len(checks))
        if not checks:
            state["kv"] = kv
        checks.append((kv==state["kv"]).all())

    hook = lm.text.register_forward_hook(inspect)
    try:
        yield state
    finally:
        hook.remove()
    require(checks and torch.stack(checks).all().item() and torch.isfinite(state["kv"]).all().item(),
            "donor cache changed")
    state.update(hashes=digest_pair(state["kv"]),steps=len(checks))


@contextmanager
def mixed(lm,pack,bounds,donor,arm):
    """Two stock, causal, same-shape SDPA calls per layer. All other columns are shared."""
    require(arm in ARMS and bounds==boundaries(pack) and lm.n_layers==LAYERS
            and donor.shape==(LAYERS,2,1,4,24,128) and donor.dtype==torch.bfloat16,
            "bad K7 shape or arm")
    table,name = engine.ALL_ATTENTION_FUNCTIONS,engine.ATTENTION_NAME
    original = table[name]
    require(original is engine._attention and engine._REQUEST is None, "inherited instrumentation")
    n = bounds[-1]
    local,used,changed,checks = [],[],[],[]
    state = {}

    def attention(module,query,key,value,attention_mask=None,dropout=0.,scaling=None,is_causal=None,**kw):
        i = module.layer_idx
        require(i==len(local) and query.shape==(1,28,n,128) and key.shape==value.shape==(1,4,n,128)
                and query.dtype==key.dtype==value.dtype==torch.bfloat16 and module.is_causal
                and attention_mask is None and not dropout and is_causal is not False
                and scaling==128**-.5 and kw.get("sliding_window") is None,
                "expected an unmasked causal prefill")
        stock,extra = original(module,query,key,value,attention_mask,dropout,scaling,is_causal,**kw)
        local.append(torch.stack((key[:,:,SLOT],value[:,:,SLOT])))
        alt = [key.clone(),value.clone()]
        for dest,src in zip(alt,donor[i]):
            dest[:,:,SLOT].copy_(src)
        used.append(torch.stack([x[:,:,SLOT] for x in alt]))
        other,_ = original(module,query,*alt,attention_mask,dropout,scaling,is_causal,**kw)
        result,counts = route(stock,other,bounds,arm)
        changed.append(counts)
        return result,extra

    def cache(module,args,output):
        require(len(local)==LAYERS, "cache before end of prefill")
        past = output.past_key_values
        live = state.get("local")
        if not checks:
            live = state["local"] = torch.stack(local)
            before = query_cache(past,n)
            checks.append(((before==live).all() & (torch.stack(used)==donor).all()
                           & torch.isfinite(live).all()))
            if arm[-1]=="0":
                # At this point all text rows are final. No cached text or
                # reference rows are copied from the donor.
                for (k,v),(dk,dv) in zip(past,donor,strict=True):
                    k[:,:,SLOT].copy_(dk)
                    v[:,:,SLOT].copy_(dv)
        now = query_cache(past,n+len(checks)-1)
        checks.append((now==(live if arm[-1]=="1" else donor)).all())

    hook = lm.text.register_forward_hook(cache)
    table[name] = attention
    try:
        yield state
    finally:
        table[name] = original
        hook.remove()
    require(len(checks)>=2 and torch.stack(checks).all().item(), "incorrect prefill or decoding cache")
    live = state.pop("local")
    counts = torch.stack(changed).tolist()
    verify_counts(counts,arm,bounds)
    # For K and V separately, count differing physical rows at each layer.
    diff = (live!=donor).any(-1).any(3).squeeze(2).sum(-1).tolist()
    require(all(min(x)>0 for x in diff), "identical query image operands")
    state.update(live=digest_pair(live),changed=counts,kv_diff=diff,steps=len(checks)-1,
                 cache_source=arm[-1],cache_checked=True)
