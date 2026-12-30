"""A6. Preserve H24's top 24 rows and summarize the other 552 at 48 anchors.

Run as a native worker with --arms bg.mean bg.anchor bg.scale bg.roll.
All four routes use identical sorted image coordinates. The background
reduction runs on CPU once per item for byte-for-byte BF16 replay.
"""
from __future__ import annotations

import sys

import torch

from . import inc_routes as base
from .cohort import KINDS
from .runlog import tensor_digest

ARMS = ("bg.mean", "bg.anchor", "bg.scale", "bg.roll")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def partition(core):
    """Six four-row bands. Floor boundaries split each column-major remainder into eight groups."""
    kept = set(core)
    require(len(core) == len(kept) == 24 and min(kept) >= 0 and max(kept) < 576, "invalid core")
    groups = []
    for band in range(6):
        cells = [j for c in range(24) for r in range(4)
                 if (j := 96 * band + 24 * r + c) not in kept]
        n = len(cells)
        for i in range(8):
            block = cells[i*n//8:(i+1)*n//8]
            size = len(block)
            sx, sy = sum(j % 24 for j in block), sum(j // 24 for j in block)
            # Squared distance to the geometric centroid, scaled by size**2.
            anchor = min(block, key=lambda j: (((j % 24)*size-sx)**2 + ((j // 24)*size-sy)**2, j))
            groups.append((anchor, block))
    groups.sort()
    require(sorted(list(core) + [j for _, b in groups for j in b]) == list(range(576))
            and all(9 <= len(b) <= 12 for _, b in groups), "invalid background partition")
    return groups


def prepare(x, seed):
    q = x["z"].cpu()
    core = base.select("late24", x, seed).tolist()
    groups = partition(core)
    anchors, blocks = map(list, zip(*groups))
    real = q[anchors]
    means = torch.stack([q[b].float().mean(0) for b in blocks])
    norms = real.double().norm(dim=1)
    scales = norms / means.double().norm(dim=1)
    require(torch.isfinite(scales).all() and (norms > 0).all(), "degenerate anchor or mean")
    scaled = (means.double()*scales[:, None]).to(q.dtype)
    mean = means.to(q.dtype)
    backgrounds = dict(zip(ARMS, (mean, real, scaled, mean.roll(19, 0))))
    return core, anchors, blocks, backgrounds


def route(arm, x, z, seed):
    if arm == "q16.pool":  # inc_native --witness
        return base.route(arm, x, z, seed)
    require(arm in ARMS and x["z"].dtype == z.dtype == torch.bfloat16, "unexpected route or dtype")
    if "_backdrop" not in x:  # inc_native supplies a fresh feature dictionary per item
        x["_backdrop"] = prepare(x, seed)
    core, anchors, blocks, backgrounds = x["_backdrop"]
    q = x["z"]
    bg = backgrounds[arm]
    norm = bg.double().norm(dim=1)
    target = backgrounds["bg.anchor"].double().norm(dim=1)
    err = float((norm / target - 1).abs().max())
    require(arm != "bg.scale" or err <= .01, "norm mismatch")
    indices = torch.tensor(core + anchors, device=q.device)
    cells, order = indices.sort()
    vals = torch.cat((q[indices[:24]], bg.to(q.device)))[order]
    r, ri, info = base.reference("pool", z, q, cells)
    require(len(r) == 16 and len(vals) == 72 and (cells.diff() > 0).all()
            and torch.isfinite(vals).all() and torch.isfinite(r).all(), "invalid A6 inputs")
    sel = dict(query_mode="late24+48", query_cells=cells.tolist(), ref_mode="pool", ref_anchors=ri.tolist(),
               reference=info, reference_stats=base.descriptor(r), query_stats=base.descriptor(vals),
               support_z_sha=tensor_digest(z), core=core, anchors=anchors, groups=blocks,
               counts=[len(b) for b in blocks], expression=arm, roll=19 if arm == "bg.roll" else 0,
               bg_norms=norm.tolist(), norm_error=err, bg_sha=tensor_digest(bg))
    return r, ri, vals, cells, sel


def main():
    from . import inc_native as native
    args = native.arguments()
    require(tuple(args.arms) == ARMS and tuple(args.kinds) == KINDS and not args.shift, "expected A6 four arms and three tasks")
    require(not args.witness or args.support == "R1", "R1 witness only")
    previous = native.routes
    try:
        native.routes = sys.modules[__name__]
        native.run(args)
    finally:
        native.routes = previous


if __name__ == "__main__":
    main()
