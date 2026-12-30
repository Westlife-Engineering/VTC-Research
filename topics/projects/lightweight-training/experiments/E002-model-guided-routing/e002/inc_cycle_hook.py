"""O4. Run SDPA in the layer's read order and add its output in residual order.

Only the 12 second-image rows change order. M-RoPE follows each row. Cache
positions still enumerate slots, and every decode step consumes the actual
keys and values written in each layer's order. No global function changes.
"""
from contextlib import contextmanager
from dataclasses import replace

import torch

from .inc_source_swap import require
from .runlog import tensor_digest

DEPTH = 28
ORDERS = dict(F="F"*28, R="R"*28, FR="FR"*14, RF="RF"*14,
              F14R14="F"*14+"R"*14, R14F14="R"*14+"F"*14,
              mask="F"*28, cut="F"*28)


def reversal(pack):
    rows = pack.query_rows
    length = pack.embeds.shape[1]
    require(len(pack.ref_rows)==16 and rows.shape==(12,) and int(pack.ref_rows[-1])<int(rows[0])
            and int(rows[-1])<length-1 and bool((rows.diff()==1).all()), "expected contiguous 16 + 12 layout")
    take = torch.arange(length, device=rows.device)
    take[rows] = rows.flip(0)
    return take


def physical_reverse(pack):
    """Independent physical control. Move embeddings, original indices and coordinates before the LM."""
    take = reversal(pack)
    rev = replace(pack, embeds=pack.embeds.index_select(1,take), pos=pack.pos.index_select(2,take),
                  index=[pack.index[0],pack.index[1].flip(0)])
    for x,y,axis in ((pack.embeds,rev.embeds,1),(pack.pos,rev.pos,2)):
        require(torch.equal(y.index_select(axis,pack.query_rows),x.index_select(axis,pack.query_rows).flip(axis))
                and torch.equal(y.index_select(axis,take),x), "physical reversal")
    return rev


def explicit_mask(pack, cut):
    """Both controls pass a BF16 additive mask to the same SDPA path."""
    n = pack.embeds.shape[1]
    mask = pack.embeds.new_full((1,1,n,n),-torch.inf).triu_(1)
    if cut:
        i,j = torch.tril_indices(12,12,-1,device=mask.device)
        mask[0,0,pack.query_rows[i],pack.query_rows[j]] = -torch.inf
    return mask


def same_bytes(a,b):
    return (a.shape==b.shape and a.dtype==b.dtype and
            torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8)))


class _Reader:
    def __init__(self, lm, pack, arm, physical):
        require(lm.n_layers==DEPTH and arm in ORDERS and (not physical or arm=="R"), "O4 protocol")
        self.pack, self.order, self.physical = pack, ORDERS[arm], physical
        self.take = reversal(pack)
        self.length = len(self.take)
        self.base = int(pack.pos.max())+1
        require(pack.embeds.dtype==torch.bfloat16 and torch.equal(pack.pos[0],pack.pos[0].index_select(1,self.take)),
                "unexpected dtype or temporal positions")
        self.mask = explicit_mask(pack,arm=="cut") if arm in ("mask","cut") else None
        self.trace = dict(order=self.order,query_rows=pack.query_rows.tolist(),changed=[],steps=[],
                          mask_sha256=tensor_digest(self.mask) if self.mask is not None else None)
        self.saved = self.cache = None
        self.changed = []
        self.current = None

    def rotary(self, module, args, result):
        """The text model computes a single shared [3,1,n,d] cosine/sine pair per call."""
        _, self.pos = args
        step = len(self.trace["steps"])
        self.prefill = step==0
        expected = self.pack.pos if self.prefill else self.pos.new_full((3,1,1),self.base+step-1)
        require(torch.equal(self.pos,expected), "unexpected rotary positions")
        self.rope = result
        self.flipped = (tuple(x.index_select(2,self.take) for x in result)
                        if self.prefill and not self.physical and "R" in self.order else None)
        self.layer = 0
        self.positions = None
        self.used_rope, self.keys, self.values = [], [], []

    def pre(self, attn, args, kw):
        i, h = attn.layer_idx, kw["hidden_states"]
        require(not args and i==self.layer and self.current is None and not attn.training
                and attn.config._attn_implementation=="sdpa" and attn.is_causal and attn.sliding_window is None
                and kw["attention_mask"] is None and kw["position_embeddings"] is self.rope
                and h.shape[:2]==self.pos.shape[1:] and h.dtype==torch.bfloat16 and kw["use_cache"],
                "unexpected attention entry")
        if self.positions is None:
            self.positions = kw["cache_position"]
            require(torch.equal(kw["position_ids"],self.pos[0]), "temporal positions")
        if self.cache is None:
            self.cache = kw["past_key_value"]
        require(self.cache is not None and self.cache is kw["past_key_value"]
                and kw["cache_position"] is self.positions, "new or displaced cache")
        self.reverse = self.prefill and not self.physical and self.order[i]=="R"
        self.current = h
        if self.reverse:
            self.current = h.index_select(1,self.take)
            self.changed.append((self.current!=h).any(-1).sum())
            return args,dict(kw,hidden_states=self.current,position_embeddings=self.flipped)
        if self.prefill and self.mask is not None:
            return args,dict(kw,attention_mask=self.mask)
        # Observe stock F, physical R and all decode calls without rewriting their inputs.

    def projection(self, module, args, output):
        require(args[0] is self.current, "projection did not read the requested rows")
        if module is self.attn[self.layer].k_proj:
            self.keys.append(output)
        elif module is self.attn[self.layer].v_proj:
            self.values.append(output)

    def post(self, attn, args, kw, result):
        rope = self.flipped if self.reverse else self.rope
        require(kw["hidden_states"] is self.current and kw["position_embeddings"] is rope
                and kw["cache_position"] is self.positions
                and kw["attention_mask"] is (self.mask if self.prefill else None)
                and result[0].shape==self.current.shape and result[1] is None, "attention readback")
        self.used_rope.append(rope)
        self.layer += 1
        self.current = None
        if self.reverse:
            # The residual stream is still in raster order. Never undo the permutation in the cache.
            return result[0].index_select(1,self.take),None

    def finish_step(self, module, args, result):
        """Reconstruct each layer's K/V from observed projections and rotary inputs in one batch."""
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb

        step = len(self.trace["steps"])
        n = self.length if self.prefill else 1
        total = self.length+step
        positions = self.positions.tolist()
        require(self.layer==len(self.keys)==len(self.values)==DEPTH and self.current is None
                and self.cache is result.past_key_values and len(self.cache)==DEPTH
                and positions==list(range(total-n,total)), "layer coverage or cache position")
        attn = self.attn[0]
        shape = (DEPTH,n,attn.num_key_value_heads,attn.head_dim)
        k,v = [torch.cat(parts).view(shape).transpose(1,2) for parts in (self.keys,self.values)]
        cos,sin = [torch.cat(parts,dim=1) for parts in zip(*self.used_rope,strict=True)]
        _,k = apply_multimodal_rotary_pos_emb(k,k,cos,sin,attn.rope_scaling["mrope_section"])
        # [layer, K/V, batch, head, slots, head_dim]. Keep a detached copy to detect prefix changes.
        actual = torch.stack([torch.stack(self.cache[i]) for i in range(DEPTH)])
        added = actual[..., -n:, :]
        require(actual.shape[-2]==total and same_bytes(added,torch.stack([k,v],1).unsqueeze(2)),
                "cache differs from observed projections")
        if self.saved is not None:
            require(same_bytes(actual[..., :-1, :],self.saved), "decode changed the cache prefix")
        self.saved = actual
        if self.prefill:
            changed = iter(torch.stack(self.changed).tolist() if self.changed else [])
            counts = [next(changed) if x=="R" and not self.physical else 0 for x in self.order]
            require(all(0<c<=12 for c,x in zip(counts,self.order) if x=="R" and not self.physical),
                    "inert or out-of-span reversal")
            self.trace["changed"] = counts
        self.trace["steps"].append(dict(cache_position=positions,position_sha256=tensor_digest(self.pos),
                                        cache_lengths=[self.cache[i][0].shape[-2] for i in range(DEPTH)],
                                        kv_sha256=tensor_digest(added)))


@contextmanager
def read_order(lm, pack, arm, physical=False):
    reader = _Reader(lm,pack,arm,physical)
    reader.attn = [layer.self_attn for layer in lm.text.layers]
    hooks = []
    try:
        hooks.append(lm.text.rotary_emb.register_forward_hook(reader.rotary))
        for attn in reader.attn:
            hooks.append(attn.register_forward_pre_hook(reader.pre,with_kwargs=True))
            for proj in (attn.q_proj,attn.k_proj,attn.v_proj):
                hooks.append(proj.register_forward_hook(reader.projection))
            hooks.append(attn.register_forward_hook(reader.post,with_kwargs=True))
        hooks.append(lm.text.register_forward_hook(reader.finish_step))
        yield reader.trace
        require(reader.trace["steps"] and reader.current is None, "missing complete text call")
    finally:
        for hook in hooks:
            hook.remove()
