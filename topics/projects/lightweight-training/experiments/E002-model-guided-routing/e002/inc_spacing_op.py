"""O6. Cross-image M-RoPE spacing on the query-to-normal edges of a full raster.

Use the current arm's live projections at each layer. The only logit addition
is the ideal FP32 phase difference on top of the actual, rotated BF16 logits.
Keep the SDPA residual and never write the rotated operands into the cache.

Doses are means over heads and query cells. The spatial shares are conditional
on attending to the normal image. Region and window are aligned 6x6 and 4x4
blocks of the 24x24 raster respectively, both including the cell itself.
TV covers all causal keys. Norms are per head before and after BF16 rounding,
changed counts physical query rows, and errors/scales are absolute maxima.
"""
from contextlib import ExitStack, contextmanager
import re

import torch

from . import inc_history_op as history, lm as engine
from .inc_fuse import require
from .inc_history_op import COLUMNS, HEADS, KV, LAYERS, WIDTH, _digest, _same, _write, prefix_sha

ARMS = ("a", "i", "m", "t")
SPACING = {"ad": (102, 26), "qwen": (26, 102)}
SECTIONS = (16, 24, 24)
SIDE = 24
_AUDIT = ("phase_error", "phase_scale", "prob_error", "stock_error", "new_error", "stock_scale", "new_scale")
MEASURES = ("mass_before", "mass_after", "cell_before", "cell_after", "region_before", "region_after",
            "window_before", "window_after", "mass_l1", "cond_tv", "tv", "delta_l2", "actual_l2", "changed",
            "logit_l1", "sum_error", "mass_error", "cond_error", *_AUDIT)


def _layout(pack, model):
    n = history._layout(pack)
    lo, hi, u, stop = COLUMNS
    require(model in SPACING and pack.input_ids.size(1)-n == (200 if model == "ad" else 0), "model slots")
    gap = SPACING[model][0]
    j = torch.arange(SIDE**2, device=pack.pos.device)
    grid = torch.stack((j*0, j//SIDE, j%SIDE))

    def text(a, count):
        return torch.arange(a, a+count, device=j.device).repeat(3, 1)

    span = gap-(u-hi)
    expected = torch.cat((text(0, lo), grid+lo, text(lo+span, u-hi),
                          grid+lo+gap, text(lo+gap+span, n-stop)), 1)
    require(torch.equal(pack.pos[:, 0], expected), "original M-RoPE spacing or raster")
    return n


def _phase(pos, inv):
    """The decoder splits both halves into T/H/W, with a shared frequency per pair."""
    pieces = inv.float().split(SECTIONS)
    angles = torch.cat([pos[i, 0, :, None].float()*part for i, part in enumerate(pieces)], -1)
    both = torch.cat((angles, angles), -1)
    return both.cos(), both.sin()


def _rotate(x, phase):
    cos, sin = phase
    a, b = x.chunk(2, -1)
    return x*cos + torch.cat((-b, a), -1)*sin


def _tables(pack, model, arm, rotary):
    lo, hi, u, stop = COLUMNS
    orig, target = SPACING[model]
    shift = 0 if arm == "a" else target-orig
    inv = rotary.inv_freq
    require(rotary.attention_scaling == 1 and inv.shape == (WIDTH//2,) and
            inv.device == pack.pos.device and torch.isfinite(inv).all() and (inv > 0).all(), "rotary frequencies")
    r, q = pack.pos[:, :, lo:hi], pack.pos[:, :, u:stop]
    phases = tuple(_phase(pos, inv) for pos in (r, q, r-shift, q+shift))
    idx = torch.arange(SIDE**2, device=inv.device)
    regions = []
    for edge in (6, 4):
        group = (idx//SIDE//edge)*(SIDE//edge) + idx%SIDE//edge
        regions.append((group[:, None] == group[None, :]).float())
    future = torch.arange(stop, device=inv.device)[None, :] > (idx+u)[:, None]
    return phases, regions, future


def _phase_delta(raw_q, raw_k, phases, direct):
    r, q, r_alt, q_alt = phases
    q0, k0 = _rotate(raw_q.float(), q), _rotate(raw_k.float(), r)
    # Delta-Q over the image only. The forward's actual Q and K remain intact.
    dq = _rotate(raw_q.float(), q_alt) - q0
    k = engine.repeat_kv(k0, HEADS//KV).transpose(-1, -2)
    delta = (dq @ k).mul_(WIDTH**-.5)
    if not direct:
        return delta, ()
    dk = _rotate(raw_k.float(), r_alt) - k0
    reverse = (q0 @ engine.repeat_kv(dk, HEADS//KV).transpose(-1, -2)).mul_(WIDTH**-.5)
    scale = raw_q.float().norm(dim=-1).amax()*raw_k.float().norm(dim=-1).amax()*WIDTH**-.5
    return delta, ((delta-reverse).abs().amax(), scale)


def _shares(conditional, regions):
    mean = conditional.mean((0, 1))
    return (mean.diagonal().mean(), *((mean*mask).sum()/mean.shape[0] for mask in regions))


def _weights(logits, delta, regions, arm):
    """Return delta weights, in native column order except for i/a (normal keys only).

    Keep both group masses explicitly. In particular, 1-p can round to zero
    even when the remaining causal keys have positive probability.
    """
    lo, hi, _, _ = COLUMNS
    x = logits[..., lo:hi]
    y = x+delta
    rest = torch.cat((logits[..., :lo], logits[..., hi:]), -1)
    outside = rest.logsumexp(-1)

    def masses(group):
        return torch.stack((group.logsumexp(-1), outside), -1).softmax(-1).unbind(-1)

    p, other = masses(x)
    b = x.softmax(-1)
    pn, other_n = masses(y) if arm in ("m", "t") else (p, other)
    bn = y.softmax(-1) if arm in ("i", "t") else b
    # Conditional-only leaves every outside probability exactly unchanged.
    if arm in ("i", "a"):
        inner = (bn-b)*p[..., None]
        dw = inner
    else:
        inner = (pn-p)[..., None]*b if arm == "m" else pn[..., None]*bn - p[..., None]*b
        outer = rest.softmax(-1).mul_((other_n-other)[..., None])
        dw = torch.cat((outer[..., :lo], inner, outer[..., lo:]), -1)
    before, after = _shares(b, regions), _shares(bn, regions)
    summary = (p.mean(), pn.mean(), *(v for pair in zip(before, after) for v in pair),
               (pn-p).abs().mean(), (bn-b).abs().sum(-1).mean()*.5, dw.abs().sum(-1).mean()*.5)
    errors = (dw.sum(-1).abs().amax(), (inner.sum(-1)-(pn-p)).abs().amax(),
              torch.maximum((bn.sum(-1)-1).abs().amax(), (b.sum(-1)-1).abs().amax()))
    return dw, summary, errors


def _direct(logits, delta, dw, values, old, moved, arm):
    """Independent ungrouped softmax. A constant logit offset exchanges mass only."""
    lo, hi, _, _ = COLUMNS
    x = logits[..., lo:hi]
    shift = ((x+delta).logsumexp(-1)-x.logsumexp(-1))[..., None]
    target = logits.clone()
    target[..., lo:hi] += {"i": delta-shift, "m": shift, "t": delta, "a": delta}[arm]
    p, w = logits.softmax(-1), target.softmax(-1)
    diff = w-p
    if arm in ("a", "i"):
        diff[..., lo:hi] -= dw
    else:
        diff -= dw
    return (diff.abs().amax(), *history._audit(old, moved, p @ values, w @ values))


def _layer(stock, query, key, value, raw_q, raw_k, tables, arm, direct):
    lo, hi, u, stop = COLUMNS
    phases, regions, future = tables
    ok = _same(query[:, :, u:stop], _rotate(raw_q, tuple(z.bfloat16() for z in phases[1])))
    ok &= _same(key[:, :, lo:hi], _rotate(raw_k, tuple(z.bfloat16() for z in phases[0])))
    delta, audit = _phase_delta(raw_q, raw_k, phases, direct)
    keys = engine.repeat_kv(key[:, :, :stop], HEADS//KV).float()
    logits = (query[:, :, u:stop].float() @ keys.transpose(-1, -2)).mul_(WIDTH**-.5)
    logits.masked_fill_(future, -torch.inf)
    dw, summary, errors = _weights(logits, delta, regions, arm)
    v = engine.repeat_kv(value[:, :, :stop], HEADS//KV).float()
    update = dw @ (v[..., lo:hi, :] if arm in ("a", "i") else v)
    old = stock[:, u:stop].transpose(1, 2)
    moved = torch.where(update == 0, old, (old.float()+update).to(old.dtype))
    out, changed, scope = _write(stock, u, stop, moved)
    ok &= scope & _same(out[:, u:stop].transpose(1, 2), moved)
    if arm == "a":
        ok &= _same(out, stock)
    if direct:
        audit += _direct(logits, delta, dw, v, old, moved, arm)
    else:
        audit = (logits.new_zeros(()),)*len(_AUDIT)
    doses = torch.stack((*summary, update.norm(dim=-1).mean(), (moved.float()-old.float()).norm(dim=-1).mean(),
                         changed, delta.abs().mean(), *errors, *audit))
    return out, doses, ok


def validate(receipt, model, arm, first):
    """Offline validation of one JSON round-tripped generation."""
    require(model in SPACING and arm in ARMS and type(first) is bool and receipt["model"] == model and
            receipt["arm"] == arm and receipt["direct"] is first and receipt["cache_checked"] is True and
            receipt["columns"] == list(COLUMNS) and receipt["sections"] == list(SECTIONS) and
            receipt["spacing"] == list(SPACING[model]) and type(receipt["steps"]) is int and receipt["steps"] > 0,
            "spacing metadata")
    for field in ("prefix_sha", "normal_sha", "inv_freq_sha", "cache_sha"):
        val = receipt[field]
        require(val is None if field == "cache_sha" and not first else
                isinstance(val, str) and re.fullmatch("[0-9a-f]{64}", val), "spacing digest")
    d = torch.as_tensor(receipt["doses"], dtype=torch.float64)
    require(d.shape == (LAYERS, len(MEASURES)) and d.isfinite().all() and (d >= 0).all(), "spacing doses")
    p, pn, c, cn, r, rn, w, wn, dm, dc, tv, norm, actual, changed, change, err, mass, cond = d[:, :18].T
    eps = 5e-6
    require((d[:, :11] <= 1+eps).all() and (d[:, :2] > 0).all() and
            (torch.stack((err, mass, cond)) < eps).all() and (changed == changed.floor()).all() and
            (changed <= SIDE**2).all(), "spacing probabilities")
    require((c <= torch.minimum(w, r)+eps).all() and (cn <= torch.minimum(wn, rn)+eps).all() and
            ((p-pn).abs() <= dm+eps).all() and ((d[:, 2:8:2]-d[:, 3:8:2]).abs() <= dc[:, None]+eps).all() and
            (dm <= tv+eps).all() and (tv <= dm+dc+eps).all(), "spacing shares")
    if arm in ("a", "i"):
        require((p == pn).all() and (dm == 0).all(), "mass was not held fixed")
    else:
        require((dm > 0).all(), "missing mass dose")
    if arm in ("a", "m"):
        require((d[:, 2:8:2] == d[:, 3:8:2]).all() and (dc == 0).all() and
                ((dm-tv).abs() < eps).all(), "conditional distribution was not held fixed")
    else:
        require((dc > 0).all(), "missing conditional dose")
    effects = torch.stack((tv, norm, actual, changed, change))
    require((effects == 0).all() if arm == "a" else (effects > 0).all(), "spacing intervention or identity")
    if first:
        phase, scale, prob, e, f, y, z = d[:, -len(_AUDIT):].T
        require((scale > 0).all() and (phase <= 6e-5*scale+1e-6).all() and (prob < 1e-4).all() and
                (y > 0).all() and (z > 0).all() and (e <= .025*y+1e-5).all() and
                (f <= 1.005*e+.005*z+1e-5).all(), "phase equivalence or direct reconstruction")
        if arm == "a":
            require((phase == 0).all() and (prob == 0).all() and (e == f).all() and (y == z).all(), "identity audit")
    else:
        require((d[:, -len(_AUDIT):] == 0).all(), "unexpected direct audit")


@contextmanager
def intervene(lm, pack, model, arm, first):
    """Wrap a single LM.answer. The receipt is complete only after context exit."""
    n = _layout(pack, model)
    lo, hi, u, stop = COLUMNS
    table, name = engine.ALL_ATTENTION_FUNCTIONS, engine.ATTENTION_NAME
    original = table[name]
    device = pack.embeds.device
    config = lm.text.config
    require(arm in ARMS and type(first) is bool and lm.n_layers == LAYERS and
            not torch.backends.cuda.matmul.allow_tf32 and not torch.is_autocast_enabled(device.type) and
            original is engine._attention and engine._REQUEST is None and config._attn_implementation == "sdpa" and
            tuple(config.rope_scaling["mrope_section"]) == SECTIONS, "spacing configuration or inherited patch")
    rotary = lm.text.rotary_emb
    tables = _tables(pack, model, arm, rotary)
    prefix = prefix_sha(pack)
    freq = _digest(rotary.inv_freq)
    saved = slice(None, n) if first else slice(lo, hi)
    local = torch.empty((LAYERS, 2, 1, KV, n if first else hi-lo, WIDTH), device=device, dtype=torch.bfloat16)
    doses, checks, steps, raw, receipt = [], [], [], {}, {}

    def phase_hook(module, args, outputs):
        if steps:
            require(args[1].shape == (3, 1, 1), "decode rotary shape")
            checks.append((args[1] == pack.pos.max()+len(steps)).all())
            return
        require(not checks and len(outputs) == 2 and args[1].shape == pack.pos.shape, "prefill rotary call")
        checks.append((args[1] == pack.pos).all())
        for j, trig in enumerate(outputs):
            require(trig.shape == (3, 1, n, WIDTH) and trig.dtype == local.dtype, "rotary tensor")
            selected = torch.cat([part[i % 3, 0] for i, part in enumerate(trig.split(SECTIONS*2, -1))], -1)
            for phase, rows in zip(tables[0][:2], (slice(lo, hi), slice(u, stop)), strict=True):
                checks.append(_same(selected[rows], phase[j].bfloat16()))

    def capture(module, args, output):
        if steps:
            require(output.size(1) == 1 and engine._REQUEST is None, "unexpected decode projection")
            return
        require(len(doses) < LAYERS and checks and module not in raw, "unexpected projection")
        attn = lm.text.layers[len(doses)].self_attn
        is_q = module is attn.q_proj
        heads = HEADS if is_q else KV
        require((is_q or module is attn.k_proj) and output.shape == (1, n, heads*WIDTH) and
                output.dtype == local.dtype and output.device == device, "wrong projection shape or layer")
        rows = slice(u, stop) if is_q else slice(lo, hi)
        raw[module] = output[:, rows].unflatten(-1, (heads, WIDTH)).transpose(1, 2)

    def attention(module, query, key, value, attention_mask=None, dropout=0., scaling=None, is_causal=None, **kw):
        i = len(doses)
        request = engine._REQUEST
        require(i < LAYERS and module is lm.text.layers[i].self_attn and module.layer_idx == i and not steps and
                request is not None and request.tap is None and request.block is None and
                set(raw) == {module.q_proj, module.k_proj} and tuple(module.rope_scaling["mrope_section"]) == SECTIONS
                and query.shape == (1, HEADS, n, WIDTH) and key.shape == value.shape == (1, KV, n, WIDTH)
                and query.dtype == key.dtype == value.dtype == local.dtype and
                query.device == key.device == value.device == device and module.is_causal and
                module.num_key_value_groups == HEADS//KV and attention_mask is None and not dropout and
                is_causal is not False and scaling == WIDTH**-.5 and kw.get("sliding_window") is None,
                "expected ordered causal BF16 prefill")
        for dest, source in zip(local[i], (key, value), strict=True):
            dest.copy_(source[:, :, saved])
        stock, extra = original(module, query, key, value, attention_mask, dropout, scaling, is_causal, **kw)
        require(stock.shape == (1, n, HEADS, WIDTH) and stock.dtype == local.dtype and extra is None, "SDPA output")
        out, dose, ok = _layer(stock, query, key, value, raw.pop(module.q_proj), raw.pop(module.k_proj),
                               tables, arm, first)
        doses.append(dose)
        checks.append(ok)
        return out, None

    def cache(module, args, kwargs, output):
        require(len(doses) == LAYERS and kwargs.get("use_cache") is True and not raw, "incomplete prefill")
        if not steps:
            require(kwargs["inputs_embeds"] is pack.embeds and kwargs["position_ids"] is pack.pos and
                    kwargs.get("past_key_values") is None, "different packed input")
        else:
            require(module.config._attn_implementation == "sdpa" and engine._REQUEST is None and
                    kwargs["inputs_embeds"].size(1) == 1 and kwargs.get("past_key_values") is not None,
                    "instrumented decode")
        rows = []
        for k, v in output.past_key_values:
            require(k.shape == v.shape == (1, KV, n+len(steps), WIDTH) and k.dtype == v.dtype == local.dtype,
                    "decoder cache length")
            rows.extend((k[:, :, saved], v[:, :, saved]))
        require(len(rows) == 2*LAYERS, "cache depth")
        steps.append(_same(torch.stack(rows).view_as(local), local))

    with ExitStack() as stack:
        stack.callback(rotary.register_forward_hook(phase_hook).remove)
        stack.callback(lm.text.register_forward_hook(cache, with_kwargs=True).remove)
        for layer in lm.text.layers:
            attn = layer.self_attn
            for proj in (attn.q_proj, attn.k_proj):
                stack.callback(proj.register_forward_hook(capture).remove)
        table[name] = attention
        try:
            yield receipt
        finally:
            table[name] = original
    require(steps and len(doses) == LAYERS and engine._REQUEST is None and not raw and
            config._attn_implementation == "sdpa" and
            torch.stack([*checks, *steps, local.isfinite().all()]).all().item(), "spacing scope, rotation or cache")
    receipt.update(model=model, arm=arm, direct=first, columns=list(COLUMNS), sections=list(SECTIONS),
                   spacing=list(SPACING[model]), steps=len(steps), prefix_sha=prefix, inv_freq_sha=freq,
                   cache_checked=True, cache_sha=_digest(local) if first else None,
                   normal_sha=_digest(local[..., lo:hi, :] if first else local),
                   doses=torch.stack(doses).tolist())
    validate(receipt, model, arm, first)
