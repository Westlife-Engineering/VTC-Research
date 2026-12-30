"""M7. Share one visual MLP projection within a cell, after attention.

All projections still run at the stock length. No compute savings are measured
here. Layers and rows in the trace are one-based block numbers and full call
sizes respectively. Doses are FP32 L2 distances over 4 x channels, query only.
"""
from contextlib import contextmanager
from functools import partial
import hashlib
import math

import torch


MODES = ("a", "g", "u", "b", "p", "e", "f")
LAYERS = tuple(range(25, 32))
CELLS, UNIT = 576, 4
ROWS = CELLS * UNIT


def _require(ok, reason):
    if not ok:
        raise ValueError("M7: " + reason)


def _same(x, y):
    return torch.equal(x.contiguous().view(torch.int16), y.contiguous().view(torch.int16))


def _shared(x):
    """Keep native window order. Only the final image is the query."""
    shared = x.clone()
    q = x[-ROWS:].reshape(CELLS, UNIT, -1)
    shared[-ROWS:].view_as(q).copy_(q.float().mean(1, keepdim=True).to(x.dtype))
    return shared


def _distance(x, y):
    delta = x[-ROWS:].float().sub_(y[-ROWS:])
    return torch.linalg.vector_norm(delta.view(CELLS, -1), dim=1)


def _change(before, after):
    d = _distance(before, after)
    total = torch.linalg.vector_norm(d)
    base = torch.linalg.vector_norm(before[-ROWS:], dtype=torch.float32)
    return dict(changed=(d > 0).sum(), l2=total, max_cell_l2=d.max(),
                relative=total / base.clamp_min(torch.finfo(torch.float32).tiny))


def _ratio(g, u):
    lo, hi = torch.minimum(g, u), torch.maximum(g, u)
    valid = lo > 0
    ratio = lo / hi.clamp_min(torch.finfo(torch.float32).tiny)
    n = valid.sum()
    return dict(n=n, zero_g=(g == 0).sum(), zero_u=(u == 0).sum(),
                ratio_mean=ratio.sum() / n.clamp_min(1),
                ratio_min=ratio.masked_fill(~valid, 1).min(),
                within_1pct=(ratio >= .99).sum())


def _shrink(original, raw, norm, target):
    # Copy equal doses exactly, including signed zeros. Never rescale support.
    base = original[-ROWS:].float().view(CELLS, UNIT, -1)
    q = raw[-ROWS:].view_as(base)
    scale = target / norm.clamp_min(torch.finfo(torch.float32).tiny)
    scaled = base + (q.float() - base) * scale[:, None, None]
    result = raw.clone()
    result[-ROWS:].view_as(q).copy_(torch.where(
        (target == norm)[:, None, None], q, scaled.to(raw.dtype)))
    return result


def _balance(original, g, u, mode):
    """Both counterfactuals use this call's input, not the other arm's history."""
    dg, du = _distance(g, original), _distance(u, original)
    target = torch.minimum(dg, du)
    eg, fu = _shrink(original, g, dg, target), _shrink(original, u, du, target)
    ag, au = _distance(eg, original), _distance(fu, original)
    report = dict(before=_ratio(dg, du), after=_ratio(ag, au))
    return (eg if mode == "e" else fu), report


def _fingerprints(parts):
    # One transfer. Each digest covers every row including AD support, taking
    # channels 0, stride, 2*stride ... for k=min(8,width,hidden), stride=D//k.
    k = min(8, *(x.size(1) for x in parts.values()))
    sample = torch.stack([x[:, :k*(x.size(1)//k):x.size(1)//k] for x in parts.values()])
    raw = sample.contiguous().view(torch.uint8).cpu().numpy()
    return {key: hashlib.sha256(row).hexdigest() for key, row in zip(parts, raw, strict=True)}


def _finish(parts, extra, changes, balance):
    """Validate full tensors, not just the sampled trace. Batch scalar readback."""
    tensors = {id(x): x for x in (*parts.values(), *extra)}
    bounds = [v for t in tensors.values() for v in torch.aminmax(t)]
    metrics = changes + (list(balance.values()) if balance else [])
    values = [v for group in metrics for v in group.values()]
    host = torch.stack([x.float() for x in bounds + values]).tolist()
    _require(all(map(math.isfinite, host)), "nonfinite tensor or dose")
    numbers = iter(host[len(bounds):])
    for group in metrics:
        for key, value in group.items():
            number = next(numbers)
            group[key] = number if value.is_floating_point() else int(number)
        if group.get("n") == 0:
            group["ratio_mean"] = group["ratio_min"] = None


def _hook(layer, mode, ad, trace, mlp, args, output):
    _require(layer == 25 + len(trace) and len(args) == 1 and not mlp.training,
             "unexpected layer order, arguments or training mode")
    x, = args
    rows = ROWS * (1 + ad)
    _require(x.ndim == 2 and x.size(0) == rows and output.shape == x.shape
             and x.dtype == output.dtype == torch.bfloat16, "stock input or output shape/dtype")
    gate = mlp.act_fn(mlp.gate_proj(x))
    up = mlp.up_proj(x)
    _require(gate.ndim == 2 and gate.size(0) == rows and gate.shape == up.shape
             and gate.dtype == up.dtype == x.dtype, "projection shape/dtype")
    product = gate * up
    gate_new, up_new, extra, balance = gate, up, [], None
    if mode == "p":
        gate_new = _shared(gate)
    elif mode != "a":
        mean = _shared(x)
        extra.append(mean)
        if mode in ("g", "b", "e", "f"):
            gate_new = mlp.act_fn(mlp.gate_proj(mean))
        if mode in ("u", "b", "e", "f"):
            up_new = mlp.up_proj(mean)

    if mode in ("e", "f"):
        pg, pu = gate_new * up, gate * up_new
        g, u = mlp.down_proj(pg), mlp.down_proj(pu)
        extra.extend((gate_new, up_new, pg, pu, g, u))
        result, balance = _balance(output, g, u, mode)
        if mode == "e":
            up_new, product_new = up, pg
        else:
            gate_new, product_new = gate, pu
    else:
        product_new = product if mode == "a" else gate_new * up_new
        result = mlp.down_proj(product_new)

    _require(result.shape == output.shape and result.dtype == output.dtype, "replacement shape/dtype")
    if mode == "a":
        _require(_same(output, result), "stock reconstruction not bitwise identical")
    if ad:
        _require(_same(output[:ROWS], result[:ROWS]), "support changed")
    parts = dict(input=x, gate=gate, up=up, product=product, output=output,
                 gate_new=gate_new, up_new=up_new, product_new=product_new, output_new=result)
    changes = [_change(product, product_new), _change(output, result)]
    _finish(parts, extra, changes, balance)
    trace.append(dict(layer=layer, mode=mode, calls=1, rows=rows, width=x.size(1), hidden=gate.size(1),
                      support_equal=True, rebuilt_equal=True if mode == "a" else None,
                      sha256=_fingerprints(parts), product=changes[0], output=changes[1], balance=balance))
    return result


@contextmanager
def patch(vi, mode, ad):
    """Instrument exactly one stock tower pass. All new hooks are local to vi."""
    _require(mode in MODES and isinstance(ad, bool), "mode or ad flag")
    _require(len(vi.blocks) == 32 and vi.spatial_merge_unit == UNIT, "unexpected tower geometry")
    handles, trace = [], []
    try:
        for layer in LAYERS:
            fn = partial(_hook, layer, mode, ad, trace)
            handles.append(vi.blocks[layer-1].mlp.register_forward_hook(fn))
        yield trace
        _require([entry["layer"] for entry in trace] == list(LAYERS), "missing MLP calls")
    finally:
        for handle in handles:
            handle.remove()
