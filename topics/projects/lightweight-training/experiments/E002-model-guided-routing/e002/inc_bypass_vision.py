"""Z3. Two successive seven-block local updates between native global blocks.

Window-major rows enter and leave both spans at 2304 rows. In c/d each of
36 windows retains the physical top-left phase of all 16 cells. No support,
query, or control features are exchanged between modes.
"""
from contextlib import ExitStack

import torch

from . import vision
from .inc_regrid_vision import coordinates, dose, recover
from .runlog import tensor_digest


MODES = ("a", "i", "s", "b", "c", "d")
FULL = [8, 16, 24, 32]
ENTRY = (8, 16)


def _exact(left, right):
    assert left.dtype == right.dtype and left.shape == right.shape
    assert torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))


def _hashes(**items):
    return {key: tensor_digest(t) for key, t in items.items()}


def _four(x):
    assert x.dtype == torch.bfloat16 and x.ndim == 2 and len(x) == 2304
    return x.reshape(576, 4, -1)


def _norm(x):
    return x.norm(dim=-1).double().norm()


def _rounded_mean(x):
    """Cell means have the same storage precision at both ends of a span."""
    exact = _four(x).float().mean(1)
    rounded = exact.bfloat16()
    diff = rounded.float() - exact
    return rounded, dict(quant_max_abs=float(diff.abs().max()),
                         quant_relative_l2=float(_norm(diff) / _norm(exact).clamp_min(1e-30)))


def restore(x, mu, y):
    """Use a FP32 delta. Preserve signed zeros when that delta is exactly zero."""
    assert mu.shape == y.shape == (576, x.shape[1]) and mu.dtype == y.dtype == torch.bfloat16
    delta = (y.float() - mu.float())[:, None]
    rows = _four(x)
    updated = (rows.float() + delta).bfloat16()
    return torch.where(delta == 0, rows, updated).reshape_as(x)


def _effect(x, out):
    """Report both the total update and the change of within-cell contrasts, relative to input L2."""
    old = _four(x).float()
    new = _four(out).float()
    change = new - old
    denom = _norm(old).clamp_min(1e-30)
    contrast = new - new.mean(1, keepdim=True)
    return dict(update_relative_l2=float(_norm(change)/denom),
                update_changed_rows=int((change != 0).any(-1).sum()),
                detail_relative_l2=float(_norm(contrast - (old - old.mean(1, keepdim=True)))/denom),
                remaining_detail_l2=float(_norm(contrast)/denom))


def _span(x, mode, run):
    """run receives exactly the rows to be processed. Mode i never calls it."""
    assert mode in MODES and torch.isfinite(x).all()
    mu, quant = _rounded_mean(x)
    _exact(restore(x, mu, mu), x)
    expanded = mu.repeat_interleave(4, 0)
    start = {"a": x, "s": x, "i": None, "b": expanded, "c": mu, "d": mu}[mode]
    if mode == "i":
        raw = None
        y, end_quant = mu, quant
        out = x
    else:
        raw = run(start)
        assert raw.shape == start.shape and raw.dtype == x.dtype and torch.isfinite(raw).all()
        if mode in ("c", "d"):
            y = raw
            end_quant = dict(quant_max_abs=0., quant_relative_l2=0.)
        else:
            y, end_quant = _rounded_mean(raw)
        if mode == "a":
            out = raw
        elif mode == "d":
            out = y.repeat_interleave(4, 0)
            _exact(_four(out), y[:, None].expand(-1, 4, -1))
        else:
            out = restore(x, mu, y)
            # Invert the broadcast independently by slot, including signed zeros.
            delta = y.float() - mu.float()
            for slot in range(4):
                p = x[slot::4]
                _exact(out[slot::4], torch.where(delta != 0, (p.float()+delta).bfloat16(), p))
    assert torch.isfinite(out).all()
    hashes = _hashes(entry=x, mu=mu, broadcast=expanded, y=y, exit=out)
    if raw is not None:
        hashes.update(_hashes(start=start, raw=raw))
    measured = dict(**dose(x, mu), **quant, **{"exit_"+k: v for k,v in end_quant.items()}, **_effect(x, out))
    return out, dict(hashes=hashes, dose=measured)


def _prefix(vi, px, grid):
    projected = []
    with vi.patch_embed.register_forward_hook(lambda m, a, y: projected.append(y)):
        x, position, full, local, window = vision.prefix(vi, px, grid)
    patch, = projected
    assert patch.shape == x.shape == (2304, 1280) and patch.dtype == x.dtype == torch.bfloat16
    assert full.tolist() == [0, 2304] and local.tolist() == list(range(0, 2305, 64))
    cells, xy = coordinates(24, x.device)
    window = window.to(x.device)
    _exact(window, cells)
    _exact(recover(x, xy, "a"), patch)
    compact = torch.arange(0, 2304, 4, device=x.device)
    small_xy = xy.index_select(0, compact)
    _exact(small_xy, torch.stack([2*(cells//24), 2*(cells%24)], dim=1))
    small = tuple(t.index_select(0, compact) for t in position)
    for coords, angles in ((xy, position), (small_xy, small)):
        phase = vi.rotary_pos_emb(48)[coords].flatten(1).repeat(1, 2)
        _exact(angles[0], phase.cos())
        _exact(angles[1], phase.sin())
    cu_small = torch.arange(0, 577, 16, dtype=torch.int32, device=x.device)
    hashes = _hashes(patch=patch, h0=x, window=window, xy=xy, cos=position[0], sin=position[1],
                     compact=compact, compact_xy=small_xy, compact_cos=small[0], compact_sin=small[1])
    return x, position, full, local, small, cu_small, window.argsort(), hashes


def _forward(vi, px, grid, mode):
    x, position, full, local, small, cu_small, inverse, hashes = _prefix(vi, px, grid)
    spans, outputs = {}, {}
    counts = [0]*32
    calls = []
    short = mode in ("c", "d")

    def inspect(k):
        def witness(module, args, kwargs, out):
            intervention = 9 <= k <= 15 or 17 <= k <= 23
            packed = short and intervention
            assert not (mode == "i" and intervention)
            assert (not calls or calls[-1] < k) and counts[k-1] == 0
            assert args[0].shape == out.shape == (576 if packed else 2304, 1280)
            assert args[0].dtype == out.dtype == torch.bfloat16
            assert kwargs["position_embeddings"] is (small if packed else position)
            assert kwargs["cu_seqlens"] is (full if k in FULL else cu_small if packed else local)
            calls.append(k)
            counts[k-1] = len(args[0])
        return witness

    with ExitStack() as hooks:
        for k, block in enumerate(vi.blocks, 1):
            hooks.enter_context(block.register_forward_hook(inspect(k), with_kwargs=True))
        x = vision.blocks(vi, x, 0, 8, full, local, position)
        for k in ENTRY:
            # The second entrance is recomputed from this arm's own first exit.
            def run(rows):
                return vision.blocks(vi, rows, k, k+7, full, cu_small if short else local,
                                     small if short else position)
            if k == 16:
                _exact(_four(x).index_select(0, inverse), outputs["h16"])
            x, spans[str(k)] = _span(x, mode, run)
            x = vision.blocks(vi, x, k+7, k+8, full, local, position)
            outputs[f"h{k+8}"] = _four(x).index_select(0, inverse)
        x = vision.blocks(vi, x, 24, 32, full, local, position)
    assert len(calls) == (18 if mode == "i" else 32) and x.shape == (2304, 1280)
    outputs["z"] = vi.merger(x).index_select(0, inverse)
    assert outputs["z"].shape == (576, 3584)
    assert all(t.dtype == torch.bfloat16 and torch.isfinite(t).all() for t in outputs.values())
    hashes.update(_hashes(**outputs))
    proof = dict(grid=grid[0].tolist(), patch=2304, blocks=counts, merger=len(x), full=FULL,
                 windows=local.tolist(), compact_windows=cu_small.tolist() if short else [],
                 hashes=hashes, spans=spans)
    return outputs, proof


@torch.no_grad()
def encode(vi, pixels):
    px, grid = pixels
    assert grid.tolist() == vision.GRID and px.shape == (2304, 1176) and px.dtype == torch.bfloat16
    assert len(vi.blocks) == 32 and [i+1 for i in vi.fullatt_block_indexes] == FULL
    assert vi.spatial_merge_unit == 4 and vi.dtype == torch.bfloat16
    features, modes = {}, {}
    for m in MODES:
        features[m], modes[m] = _forward(vi, px, grid, m)
        # Compare completed trajectories only after the entire arm has run.
        drift = modes[m]["vs_a"] = {}
        for key, t in features[m].items():
            original = features["a"][key].reshape(-1, t.shape[-1]).float()
            delta = t.reshape_as(original).float() - original
            drift[key] = dict(changed_rows=int((delta != 0).any(-1).sum()),
                              relative_l2=float(_norm(delta)/_norm(original).clamp_min(1e-30)))
    assert len({p["spans"]["8"]["hashes"]["entry"] for p in modes.values()}) == 1
    return features, dict(pixels_sha256=tensor_digest(px), modes=modes)
