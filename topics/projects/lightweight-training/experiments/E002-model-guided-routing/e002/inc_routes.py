"""Frozen native routes. No addresses, labels, masks, teacher inputs or paired query.

The only per-view inputs are Qwen visual tensors for the current image pair.
The checksum argument is only a seed for diagnostic random controls. Indices
refer to the two original 24x24 raster grids before selecting rows.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from .config import hkey
from .features import TAPS
from .signals import pool_reference, topk_stable, near_mask, diversity

HW = (24, 24)
R3 = ("scale", "rep", "repdown", "anchor", "roll", "center")
G1 = ("rare", "place", "randomtail")


def descriptor(z):
    x = z.float()
    unit = F.normalize(x)
    near = (unit @ unit.T).fill_diagonal_(-torch.inf).max(-1).values
    return dict(norm=float(x.norm(dim=-1).mean()), mean_max_cos=float(near.mean()),
                near_duplicates=int((near > .995).sum()))


def same_length(x, y):
    """Direction of x and row norm of y, keeping the original storage precision."""
    z = F.normalize(x.float(), dim=-1) * y.float().norm(dim=-1, keepdim=True)
    out = z.to(x.dtype)
    err = (out.float().norm(dim=-1) / y.float().norm(dim=-1) - 1).abs()
    if not torch.isfinite(err).all() or float(err.max()) > .01:
        raise ValueError("rescaling failed")
    return out, float(err.max())


def blocks(device):
    return torch.arange(576, device=device).reshape(4, 6, 4, 6).permute(0, 2, 1, 3).reshape(16, 36)


def representatives(z):
    """Actual row closest in cosine to the centroid of the 36 *unit* rows.

    This medoid maximizes the summed cosine with all members, breaking
    ties in raster order. Pooling itself uses the original (unnormalized) rows.
    """
    b = blocks(z.device)
    units = F.normalize(z.float(), dim=-1)[b]
    scores = (units * units.mean(1, keepdim=True)).sum(-1)
    rep = b.gather(1, scores.argmax(1, keepdim=True)).flatten()
    return rep


def reference(mode, z, q, cells):
    pool, anchors = pool_reference(z, HW)
    b = blocks(z.device)
    center = b[:, 14]  # (2,2) within a 6x6 block, upper left of the four middle cells
    assert torch.equal(b[:, 0], anchors)
    if mode == "full":
        return z, torch.arange(576, device=z.device), dict(source="full")
    if mode == "repeat64":
        fine, idx = pool_reference(z, HW, 8, 8)
        parent = (idx // 24 // 6)*4 + (idx % 24 // 6)
        assert parent.bincount(minlength=16).tolist() == [4]*16
        return pool[parent], idx, dict(source="pool", mult=4, parent=parent.tolist())
    if mode == "pool":
        return pool, anchors, dict(source="pool")
    if mode == "anchor":
        return pool, center, dict(source="pool")
    if mode == "center":
        return z[center], anchors, dict(source=center.tolist())
    rep = representatives(z)
    meta = dict(source=rep.tolist())
    val = z[rep]
    if mode == "rep":
        return val, anchors, meta
    if mode == "roll":
        src = rep.roll(5)
        assert not bool((src == rep).any())
        return z[src], anchors, dict(source=src.tolist(), shift=5)
    if mode == "scale":
        values, err = same_length(pool, val)
        return values, anchors, dict(source="pool", norm_source=rep.tolist(), rel_err=err)
    if mode == "repdown":
        values, err = same_length(val, pool)
        return values, anchors, dict(meta, norm_source="pool", rel_err=err)
    from .inc_options import reference as varied_reference
    return varied_reference(mode, z, q, cells, b, anchors, rep)


def select(mode, x, seed):
    q = x["z"]
    if mode == "full":
        return torch.arange(576, device=q.device)
    if mode in ("agree", "disperse", "randhalf", "grid24", "lowest", "filler", "perimeter", "texture"):
        from .inc_rank import choose
        return choose(mode,x,seed)
    if mode.startswith("late"):
        return torch.tensor(sorted(topk_stable(x["dev"][TAPS.index(24)], int(mode[4:]))), device=q.device)
    if mode.startswith("k"):
        return torch.tensor(sorted(topk_stable(x["dev"][TAPS.index(16)], int(mode[1:]))), device=q.device)
    if mode == "div":
        order = x["div"].tolist() if "div" in x else diversity(q, 72)
    elif mode in ("q8", "q16", "q24", "q32", "qmerger"):
        d = x["merger_dev"] if mode == "qmerger" else x["dev"][TAPS.index(int(mode[1:]))]
        order = topk_stable(d, 72)
    elif mode in G1:
        i = TAPS.index(16)
        d = x["dev"][i]
        appearance = 1-x["top5_cos"][i, :, 0]
        place = d - appearance
        if float(place.min()) < -1e-4:
            raise ValueError("global nearest neighbor worse than local match")
        ranks = topk_stable(d, 144)
        tail = ranks[48:]
        if mode == "randomtail":
            tail.sort(key=lambda j: hkey(42, "e002-control", [seed, "tail", str(j)]))
        else:
            v = (appearance if mode == "rare" else place).tolist()
            tail.sort(key=lambda j: (-v[j], j))
        order = ranks[:48] + tail[:24]
    else:
        raise KeyError(mode)
    assert len(order) == len(set(order)) == 72 and 0 <= min(order) <= max(order) < 576
    return torch.tensor(sorted(order), device=q.device)


def route(arm, x, z, seed):
    """arm = query.reference[.expression]. All positions are in original order."""
    mode, ref, *expr = arm.split(".")
    cells = select(mode, x, seed)
    q = x["z"]
    r, anchors, info = reference(ref, z, q, cells)
    v = q.index_select(0, cells)
    change = None
    if expr:
        from .inc_options import expression
        assert len(expr) == 1
        v, change = expression(expr[0], q, z, cells, seed)
    assert len(r) == len(anchors) and len(v) == len(cells)
    assert all(bool((i.diff() > 0).all()) for i in (anchors, cells))
    assert torch.isfinite(v).all() and torch.isfinite(r).all()
    assert v.dtype == r.dtype == q.dtype == z.dtype
    sel = dict(query_mode=mode, query_cells=cells.tolist(), ref_mode=ref, ref_anchors=anchors.tolist(),
               reference=info, expression=change, reference_stats=descriptor(r), query_stats=descriptor(v))
    return r, anchors, v, cells, sel
