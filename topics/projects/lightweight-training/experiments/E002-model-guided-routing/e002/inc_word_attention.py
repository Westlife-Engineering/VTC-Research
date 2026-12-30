"""H3 intervention on the eight final class tokens of a single packed SS prompt.

Q is captured before rotary embedding. Reuse this prefill's own text phases
and BF16 rotation, then compute scores and SDPA corrections in FP32.
"""
from contextlib import contextmanager, ExitStack
import math

import torch

from . import lm as engine
from .inc_focus import LAYERS, REMOVED, content_rows, require
from .questions import TYPE_OPTIONS
from .runlog import tensor_digest

ARMS = ("SS", "contrast", "remove", "sharp", "phase", "shuffle")
GAINS = (1, 2, 4, 8, 16, 32, 64, 128)
SLOT = slice(81, 105)


def readers(tok, ids, option_rows, menu, options):
    """No ground truth or other image. Validate literal '<letter>. <phrase>\n' boundaries."""
    require(list(menu) == list("ABCDEFGHI") and set(menu.values()) == TYPE_OPTIONS.keys()
            and options == {k: TYPE_OPTIONS[c] for k, c in menu.items()}, "not a type menu")
    spans = content_rows(tok, ids, option_rows, menu, options)
    plan = []
    for letter, rows in spans.items():
        dot, end = rows[0]-1, rows[-1]
        seq = ids[0, dot-1+REMOVED:end+2+REMOVED].tolist()
        require(dot > 105 and len(seq) == len(rows)+3 and tok.decode(seq[:1]) == letter
                and tok.decode(seq[1:2]) == "." and tok.decode(seq[2:-1]) == " "+options[letter]
                and tok.decode(seq[-1:]) == "\n", "class boundary")
        plan.append(dict(letter=letter, code=menu[letter], dot=dot, end=end, tokens=seq[1:-1]))
    require(len(plan) == 8 and all(a["end"] < b["dot"]-1 for a,b in zip(plan, plan[1:])), "reader overlap")
    return plan


def rotate(q, cos, sin):
    # The temporal and both spatial axes coincide on text. No inverse of a rounded Q.
    a,b = q.chunk(2, dim=-1)
    return q*cos + torch.cat((-b,a), dim=-1)*sin


def tv(p, q):
    return .5*(p-q).abs().sum(-1)


def shuffle(a, b, stock, proposal):
    """Cycle the log contrast within six stable quartets ordered by original log attention.

    Select the first gain whose TV reaches the local proposal, then interpolate
    back to stock. Use the final gain and report the shortfall if none reaches it.
    All coefficients are convex, including for degenerate stock distributions.
    """
    order = a.argsort(dim=-1, stable=True)
    donor = order.unflatten(-1, (6,4)).roll(1,-1).flatten(-2)
    d = a-b
    moved = torch.empty_like(d).scatter_(-1, order, d.gather(-1, donor))
    gains = a.new_tensor(GAINS)
    variants = (a.unsqueeze(-2)+gains[:,None]*moved.unsqueeze(-2)).softmax(-1)
    desired = tv(proposal, stock)
    distances = tv(variants, stock.unsqueeze(-2))
    # A permuted vector can differ by one rounding unit in the TV reduction.
    hit = distances + 1e-7 >= desired[...,None]
    idx = torch.where(hit.any(-1), hit.int().argmax(-1), len(GAINS)-1)
    choice = variants.gather(-2, idx[...,None,None].expand(*idx.shape,1,24)).squeeze(-2)
    frac = (desired/tv(choice, stock).clamp_min(1e-30)).clamp(max=1)[...,None]
    return stock*(1-frac) + choice*frac, gains[idx]


def redistribute(a, b, pos, arm):
    """Unnormalised log attention is equivalent here. Every additive offset cancels."""
    stock = a.softmax(-1)
    gain = torch.ones_like(a[...,0])
    if arm == "SS":
        target = stock
    elif arm == "sharp":
        target = (2*a).softmax(-1)
    elif arm == "phase":
        target = (2*a-pos).softmax(-1)
    elif arm == "remove":
        target = b.softmax(-1)
    else:
        require(arm in ("contrast","shuffle"), "unknown H3 arm")
        target = (2*a-b).softmax(-1)
        if arm == "shuffle":
            shuffled,gain = shuffle(a,b,stock,target)
            return stock, shuffled, tv(stock,target), gain
    return stock, target, tv(stock,target), gain


def correction(query, keys, values, out, scale, layer, ids, raw, trig, arm):
    """Only the selected reader rows change. All unselected SDPA rows remain intact."""
    dot, end = ids.chunk(2)
    cos,sin = trig
    native = query.index_select(1,ids)
    check = rotate(raw,cos,sin)
    rope_error = (native.float()-check.float()).abs().amax()
    # The alternative queries read the same 24 already rotated, causal keys.
    prior, word = raw.chunk(2, dim=1)
    same = rotate(prior, cos[8:], sin[8:])
    previous = rotate(word, cos[:8], sin[:8])
    slot = keys[:,SLOT].float().transpose(1,2)
    b, pos = (torch.bmm(torch.cat((same,previous),1).float(),slot)*scale).chunk(2,dim=1)
    scores = torch.bmm(native[:,8:].float(), keys.float().transpose(1,2))*scale
    future = torch.arange(keys.size(1),device=keys.device)[None,:] > end[:,None]
    weights = scores.masked_fill(future, -torch.inf).softmax(-1)
    leak = weights.masked_fill(~future,0).amax()
    a = scores[...,SLOT]
    stock,target,desired,gain = redistribute(a,b,pos,arm)
    mass = weights[...,SLOT].sum(-1)
    delta = (target-stock)*mass[...,None]
    moved = .5*delta.abs().sum(-1)
    cond = tv(stock,target)
    residual = (moved-desired*mass).abs()
    before = out.index_select(0,end).transpose(0,1).float()
    rebuilt = torch.bmm(weights,values.float())
    update = torch.bmm(delta,values[:,SLOT].float())
    after = (before+update).to(out.dtype)
    gap = (after.float()-before).abs()
    changed = (gap>0).any(-1)
    metrics = dict(mass=mass.mean(), mass_max=mass.max(), mass_error=delta.sum(-1).abs().max(),
                   cond_error=(target.sum(-1)-1).abs().max(), min_weight=target.min(),
                   stock_error=(weights[...,SLOT]-stock*mass[...,None]).abs().max(),
                   tv=cond.mean(), tv_max=cond.max(), tv_goal=desired.mean(),
                   moved=moved.mean(), moved_max=moved.max(), moved_goal=(desired*mass).mean(),
                   tv_mae=(cond-desired).abs().mean(), tv_error=(cond-desired).abs().max(),
                   moved_mae=residual.mean(), moved_error=residual.max(),
                   underdose=(cond+1e-6<desired).float().sum(), mean_gain=gain.mean(),
                   rope_error=rope_error, leak=leak, sdpa_error=(rebuilt-before).abs().max(),
                   sdpa_max=before.abs().max(), update_max=update.abs().max(), gap=gap.max(),
                   rounding=(after.float()-(before+update)).abs().max(),
                   changed_heads_rows=changed.float().sum(), changed_rows=changed.any(0).float().sum())
    result = dict(zip(metrics, torch.stack(list(metrics.values())).tolist()))
    require(all(math.isfinite(x) for x in result.values()) and result["min_weight"]>=0
            and max(result[k] for k in ("mass_error","cond_error","stock_error"))<1e-6
            and result["rope_error"]==result["leak"]==0, "H3 rotation, causality or mass")
    # Retain a rotating per-layer head and reader for independent numerical reconstruction.
    h,t = (5*layer)%28, (3*layer)%8
    probe = torch.stack((a[h,t],b[h,t],pos[h,t],stock[h,t],target[h,t],weights[h,t,SLOT]))
    initial = tensor_digest(torch.cat((a,b,pos,weights,before),-1)) if layer==15 else None
    result.update(layer=layer, initial=initial, witness=[h,t], probe=probe.tolist(), gain=int(gain[h,t]))
    final = out.clone()
    final.index_copy_(0,end,after.transpose(0,1))
    return final, result


@contextmanager
def intervene(lm, pack, plan, arm):
    require(pack.query_rows.tolist()==list(range(81,105)) and pack.ref_rows.tolist()==list(range(15,79))
            and pack.pred_row==pack.embeds.size(1)-1 and arm in ARMS, "packed SS layout")
    idx = [r[k] for k in ("dot","end") for r in plan]
    require(len(set(idx))==16 and min(idx)>105 and max(idx)<pack.pred_row, "reader indices")
    ids = torch.tensor(idx,device=pack.embeds.device)
    pos = pack.pos.index_select(2,ids)
    require(torch.equal(pos, pos[:1].expand_as(pos)), "inconsistent text axes")
    table, name = engine.ALL_ATTENTION_FUNCTIONS, engine.ATTENTION_NAME
    original = table[name]
    require(original is engine._attention and engine._REQUEST is None, "inherited attention patch")
    trace, trig, raw = [], [], {}

    def phases(module, args, outputs):
        if outputs[0].size(2)==1:
            return
        require(not trig and len(outputs)==2, "multiple prefill phases")
        for z in outputs:
            values = z.index_select(2,ids)
            require(values.shape==(3,1,16,128) and torch.equal(values,values[:1].expand_as(values)),
                    "nontext rotary axes")
            trig.append(values[0,0])

    def capture(module, args, output):
        if output.size(1)>1:
            require(not raw and output.shape==(1,pack.pred_row+1,3584), "unexpected q_proj")
            raw[module] = output[0].index_select(0,ids).view(16,28,128).transpose(0,1)

    def attention(module, query, key, value, attention_mask=None, dropout=0., scaling=None, is_causal=None, **kw):
        out, extra = original(module,query,key,value,attention_mask,dropout,scaling,is_causal,**kw)
        layer = module.layer_idx+1
        if query.size(2)==1 or layer not in LAYERS:
            return out,extra
        n = pack.pred_row+1
        require(query.shape==(1,28,n,128) and key.shape==value.shape==(1,4,n,128)
                and out.shape==(1,n,28,128) and attention_mask is None and is_causal is not False
                and module.is_causal and not dropout and kw.get("sliding_window") is None
                and scaling==128**-.5 and layer==LAYERS[len(trace)] and len(trig)==2
                and query.dtype==key.dtype==value.dtype==out.dtype==torch.bfloat16, "prefill mismatch")
        keys,vals = [engine.repeat_kv(z,module.num_key_value_groups)[0] for z in (key,value)]
        after, proof = correction(query[0],keys,vals,out[0],scaling,layer,ids,raw.pop(module.q_proj),trig,arm)
        trace.append(proof)
        return after.unsqueeze(0),extra

    with ExitStack() as stack:
        stack.callback(lm.text.rotary_emb.register_forward_hook(phases).remove)
        for layer in LAYERS:
            q_proj = lm.text.layers[layer-1].self_attn.q_proj
            stack.callback(q_proj.register_forward_hook(capture).remove)
        table[name] = attention
        try:
            yield trace
            require(not raw and [r["layer"] for r in trace]==list(LAYERS), "incomplete intervention")
        finally:
            table[name] = original
