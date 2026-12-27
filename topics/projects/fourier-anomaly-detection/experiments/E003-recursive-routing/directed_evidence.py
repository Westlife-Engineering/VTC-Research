"""Last-position, single-key deletion scores at LM layer four."""
from contextlib import contextmanager
import math
from types import SimpleNamespace

import numpy as np
import torch


LAYER = 3                 # zero based
YES, NO = 9454, 2753
ROWS, VISUAL = 613, 576


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _direction(host, dtype):
    w = host.model.lm_head.weight
    a = host.lm.layers[LAYER].self_attn
    diff = w[YES].to(dtype)-w[NO].to(dtype)
    return torch.mv(a.o_proj.weight.to(dtype).T, diff).view(a.num_heads, a.head_dim)


@torch.inference_mode()
def prepare(host):
    """One FP32 (W_O.T @ (w_yes-w_no)) for this frozen model, split by query head."""
    a = host.lm.layers[LAYER].self_attn
    w = host.model.lm_head.weight
    _check(not a.training and a.layer_idx == LAYER and a.is_causal
           and not a.config.use_sliding_window, "expected causal evaluation without sliding window")
    _check(a.num_heads == a.num_key_value_heads*a.num_key_value_groups
           and a.num_heads*a.head_dim == a.hidden_size
           and 2*sum(a.rope_scaling["mrope_section"]) == a.head_dim, "bad attention layout")
    _check(w.ndim == 2 and w.shape[0] > YES and w.shape[1] == a.hidden_size
           and w.dtype == torch.bfloat16 and a.o_proj.bias is None
           and all(p.bias is not None for p in (a.q_proj, a.k_proj, a.v_proj)),
           "wrong Qwen2.5-VL projections")
    _check(not w.is_cuda or not torch.backends.cuda.matmul.allow_tf32, "disable TF32")
    return _direction(host, torch.float32)


@contextmanager
def capture(host):
    """Scope over one full-width pass including LM block 4. No replacement of SDPA."""
    layer = host.lm.layers[LAYER]
    a = layer.self_attn
    tap = SimpleNamespace(module=a)
    handles = []

    def before(_, args):
        _check(not hasattr(tap, "x"), "capture requires exactly one invocation of layer 4")
        tap.x = args[0]

    def inputs(_, args, kwargs):
        tap.rope = kwargs["position_embeddings"]
        tap.mask = kwargs.get("attention_mask")

    def projection(name):
        def save(_, args, out):
            setattr(tap, name, out)
        return save

    def context(_, args):
        tap.context = args[0][0, -1].clone()

    try:
        handles.append(layer.input_layernorm.register_forward_pre_hook(before))
        handles.append(a.register_forward_pre_hook(inputs, with_kwargs=True))
        for name in ("q", "k", "v"):
            handles.append(getattr(a, name+"_proj").register_forward_hook(projection(name)))
        handles.append(a.o_proj.register_forward_pre_hook(context))
        yield tap
        _check(hasattr(tap, "context"), "missing layer 4 attention output")
    finally:
        for handle in handles:
            handle.remove()


def _raw(host, x, pos):
    layer = host.lm.layers[LAYER]
    a = layer.self_attn
    z = layer.input_layernorm(x)
    # Retain the original 613-row GEMM shapes, including the biased Q projection.
    return SimpleNamespace(q=a.q_proj(z), k=a.k_proj(z), v=a.v_proj(z),
                           rope=host.lm.rotary_emb(x, pos))


def _rotate(a, raw):
    widths = list(a.rope_scaling["mrope_section"])*2
    cos, sin = (torch.cat([part[j % 3] for j, part in enumerate(t.split(widths, dim=-1))],
                          dim=-1)[0] for t in raw.rope)

    def apply(t, c, s):
        x, y = t.chunk(2, dim=-1)
        return t*c+torch.cat((-y, x), dim=-1)*s

    q = raw.q[0, -1].view(a.num_heads, a.head_dim)
    k, v = (z.view(ROWS, a.num_key_value_heads, a.head_dim).transpose(0, 1)
            for z in (raw.k, raw.v))
    return apply(q, cos[-1], sin[-1]), apply(k, cos, sin), v


def _row(q, k, v, refs):
    """Post-RoPE q[H,d], k,v[G,L,d]. Each contiguous H/G queries shares one KV head."""
    h, d = q.shape
    g, n, _ = k.shape
    query = q.float().reshape(g, h//g, d)
    u = refs.reshape(g, h//g, d)
    logits = torch.bmm(query, k.float().transpose(1, 2)).reshape(h, n)/math.sqrt(d)
    values = torch.bmm(u, v.float().transpose(1, 2)).reshape(h, n)
    return logits, values


def contributions(logits, values):
    """Return per-head changes (original minus deleted) and probabilities for all keys."""
    _check(logits.ndim == 2 and logits.shape == values.shape and logits.shape[1] >= 2
           and logits.dtype == values.dtype == torch.float32, "expected paired FP32 rows")
    alpha = logits.softmax(-1)
    # A dominant probability may round to 1. Re-normalize the other keys explicitly
    # for exactly one argmax per head. For all other keys 1-alpha is at least 1/2.
    top = logits.argmax(-1, keepdim=True)
    # A head-wise constant drops out. Subtract it first to make constant values
    # give exactly zero even when floating softmax weights do not sum exactly to 1.
    values = values-values.gather(1, top)
    avg = (alpha*values).sum(-1, keepdim=True)
    rest = logits.scatter(1, top, -torch.inf).softmax(-1)
    other = (rest*values).sum(-1, keepdim=True)
    peak = -alpha.gather(1, top)*other
    denominator = (1-alpha).scatter_(1, top, 1.)
    change = alpha*(values-avg)/denominator
    return change.scatter_(1, top, peak), alpha


def _double(t):
    return t.detach().cpu().double().numpy() if torch.is_tensor(t) else np.asarray(t, np.float64)


def _cpu(q, k, v, refs, indices):
    """FP64 independent GQA expansion and actual one-key-at-a-time exclusions."""
    q, k, v, refs = map(_double, (q, k, v, refs))
    h, d = q.shape
    g, n, width = k.shape
    _check(h % g == 0 and n > 1 and d == width and k.shape == v.shape
           and q.shape == refs.shape, "invalid GQA data")
    keys = np.asarray(indices)
    _check(keys.ndim == 1 and keys.dtype.kind in "iu" and len(keys)
           and 0 <= keys.min() <= keys.max() < n, "invalid masked key indices")
    alpha = np.empty((h, n))
    context = np.empty((h, d))
    signed = np.zeros(len(keys))
    scales = 0.
    for head in range(h):
        group = head//(h//g)
        logits = (q[head]*k[group]).sum(1)/math.sqrt(d)
        prob = np.exp(logits-logits.max())
        alpha[head] = prob/prob.sum()
        context[head] = (alpha[head, :, None]*v[group]).sum(0)
        value = (refs[head]*v[group]).sum(1)
        scales += float(np.abs(value).max())
        # One independent softmax per omission. Only one head is materialized at a time.
        z = np.broadcast_to(logits, (len(keys), n)).copy()
        z[np.arange(len(keys)), keys] = -np.inf
        z -= z.max(1, keepdims=True)
        np.exp(z, out=z)
        z /= z.sum(1, keepdims=True)
        signed += (context[head]*refs[head]).sum()-(z*value).sum(1)
    return dict(signed=signed, mass=alpha[:, keys].sum(0)), alpha, context, scales


def reference(q, k, v, refs, indices):
    """CPU-only reference on post-rotation tensors. indices are physical sequence IDs."""
    if torch.is_tensor(indices):
        indices = indices.detach().cpu().numpy()
    return _cpu(q, k, v, refs, indices)[0]


def _audit(host, refs, x, pos, qpos, raw, rotated, scores, alpha, captured):
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb

    a = host.lm.layers[LAYER].self_attn
    if captured is not None:
        fresh = _raw(host, x, pos)
        for i, j in zip((raw.q, raw.k, raw.v, *raw.rope),
                         (fresh.q, fresh.k, fresh.v, *fresh.rope), strict=True):
            _check(torch.equal(i, j), "captured projections or M-RoPE mismatch")
    q, k, v = (z.view(1, ROWS, -1, a.head_dim).transpose(1, 2) for z in (raw.q, raw.k, raw.v))
    q, k = apply_multimodal_rotary_pos_emb(q, k, *raw.rope, list(a.rope_scaling["mrope_section"]))
    _check(all(torch.equal(z, t) for z, t in zip((q[0, :, -1], k[0], v[0]), rotated, strict=True)),
           "post-M-RoPE row mismatch")
    # Re-project with FP64 accumulation as well as checking the independent deletion scores.
    u = _direction(host, torch.float64)
    torch.testing.assert_close(u, refs.double(), atol=2e-6, rtol=1e-4)
    oracle, probabilities, context, scale = _cpu(*rotated, u, qpos.cpu().numpy())

    def error(z, t):
        return float(np.abs(_double(z)-t).max())

    p_err = error(alpha, probabilities)
    m_err = error(scores["mass"], oracle["mass"])
    s_err = error(scores["signed"], oracle["signed"])
    _check(p_err <= 2e-4 and m_err <= 1e-3 and s_err <= 2e-4*max(1., scale),
           "independent FP64 last-row verification failed")
    info = dict(masked_rows=len(qpos), max_projection_error=error(refs, _double(u)),
                max_alpha_error=p_err, max_mass_error=m_err, max_signed_error=s_err)
    if captured is not None:
        diff = error(captured.context, context.ravel())
        _check(diff <= .05*max(1.e-6, float(np.abs(_double(v)).max())),
               "actual SDPA context differs from reconstructed final row")
        info["max_context_error"] = diff
    return info


@torch.inference_mode()
def estimate(host, refs, x, pos, qpos, audit=False, *, captured=None):
    """Scores for all 576 visual rows of the full unpadded Qwen prefix, in raster order."""
    a = host.lm.layers[LAYER].self_attn
    _check(x.shape == (1, ROWS, a.hidden_size) and x.dtype == torch.bfloat16
           and pos.shape == (3, 1, ROWS) and pos.dtype == torch.int64
           and qpos.shape == (VISUAL,) and qpos.dtype == torch.int64
           and refs.shape == (a.num_heads, a.head_dim) and refs.dtype == torch.float32
           and x.device == qpos.device == pos.device == refs.device, "invalid full prompt")
    if captured is not None:
        _check(captured.module is a and captured.x is x, "capture belongs to a different pass")
    if audit or x.device.type == "cpu":
        _check(bool(torch.isfinite(x).all()) and bool(torch.isfinite(refs).all())
               and 0 < int(qpos[0]) and int(qpos[-1]) < ROWS-1 and bool((qpos.diff() == 1).all()),
               "invalid residual, direction or visual slots")
        if captured is not None and captured.mask is not None:
            m = captured.mask
            _check(m.ndim == 4 and m.shape[-1] == ROWS
                   and bool((m[..., -1, :] == (True if m.dtype == torch.bool else 0)).all()),
                   "answer position cannot see the entire sequence")
    raw = _raw(host, x, pos) if captured is None else captured
    rotated = _rotate(a, raw)
    logits, values = _row(*rotated, refs)
    change, alpha = contributions(logits, values)
    scores = dict(signed=change.sum(0).index_select(0, qpos), mass=alpha.sum(0).index_select(0, qpos))
    info = dict(layer=LAYER+1, heads=a.num_heads, kv_heads=a.num_key_value_heads,
                tokens=ROWS, visual=VISUAL, captured=captured is not None, audited=bool(audit))
    if audit:
        info.update(_audit(host, refs, x, pos, qpos, raw, rotated, scores, alpha, captured))
    return scores, info
