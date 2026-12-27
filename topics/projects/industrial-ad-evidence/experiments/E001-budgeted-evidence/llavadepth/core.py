"""PH. Direct KV concatenation at each LLaMA block with original RoPE positions."""
import torch

BANDS = {"full":"1111","none":"0000","center":"0110","edges":"1001",
         **{"band"+str(i):"0"*i+"1"+"0"*(3-i) for i in range(4)},
         **{"drop"+str(i):"1"*i+"0"+"1"*(3-i) for i in range(4)}}


HALVES = {"front":"1100","back":"0011"}


def names(part):
    return tuple(BANDS)+(tuple(HALVES) if part=="rest" else ())


def widths(name):
    return tuple(int(s)*576 for s in (BANDS|HALVES)[name] for _ in range(8))


def mask(pre, n, width, padded, like):
    # No query reads a right pad before its own final valid token.
    length = pre + (576 if padded else width)
    out = like.new_zeros((1,1,n,length+n))
    neg = torch.finfo(out.dtype).min
    out[:,:,:,pre+width:length] = neg
    out[:,:,:,length:] = like.new_full((n,n),neg).triu(1)
    return out


class Prefix:
    def __init__(self, i, source, kept):
        self.i = i
        self.source = source
        self.kept = kept
        self.used = False

    def update(self, k, v, layer_idx, kwargs):
        assert layer_idx==self.i and not self.used
        self.used = True
        def join(x,y):
            assert x.shape==(1,32,self.kept,128) and x.device==y.device
            return torch.cat((x.expand(len(y),-1,-1,-1),y),dim=2)
        return tuple(join(x,y) for x,y in zip(self.source,(k,v),strict=True))


def readout(e, x, pos, pad, cache, arm, padded=False):
    pre = e.prefix
    start = pre+576
    h = x[:,start:]
    p = pos[:,start:]
    n = h.shape[1]
    assert len(cache)==len(e.lm.layers)==32
    masks = {w:mask(pre,n,w,padded,h) for w in (0,576)}
    for i,(layer,kv,w) in enumerate(zip(e.lm.layers,cache,widths(arm),strict=True)):
        dev = layer.input_layernorm.weight.device
        h = h.to(dev)
        assert type(layer.self_attn).__name__=="LlamaSdpaAttention"
        kept = pre+(576 if padded else w)
        # Materialize only the retained prefix for this attention call.
        source = tuple(a[:,:,:kept].contiguous().to(dev) for a in kv)
        prefix = Prefix(i,source,kept)
        h = layer(h,position_ids=p.to(dev),attention_mask=masks[w].to(dev),
                  past_key_value=prefix,use_cache=False)[0]
        assert prefix.used
    h = e.lm.norm(h.to(e.dev))
    z = e.model.lm_head(h[torch.arange(len(x),device=e.dev),pad.sum(1)-start-1]).float()
    return z
