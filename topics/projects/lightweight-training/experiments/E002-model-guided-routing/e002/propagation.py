"""Direction 2: swap one cell's four sub-vectors between two images before the last ViT block and measure the spread."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from .vision import CELLS, GRID, blocks, inverse, prefix, window_cells


def _cosine(a, b):
    """Per-cell cosine of [4N, C] window-ordered tensors, or of one cell's four rows."""
    return F.cosine_similarity(a.float().reshape(-1, 4, a.shape[-1]).flatten(1),
                               b.float().reshape(-1, 4, b.shape[-1]).flatten(1), dim=-1)


@torch.no_grad()
def swap_measure(vi, pixels_a, pixels_b, cell, swap_after=31, identity=False):
    """At the output of block `swap_after` (1-based) exchange the cell's rows between A and B, run block `swap_after+1`.

    Returns per-cell 1 - cos(output with swap, output without) in raster order for both images, and the input change.
    With `identity` nothing is exchanged: the replay must reproduce the untouched output bit for bit.
    """
    grid = torch.tensor(GRID, device=pixels_a.device)
    ha, pa, ca, wa, window = prefix(vi, pixels_a, grid)
    hb = pixels_a if identity else pixels_b
    hb, pb, cb, wb, _ = prefix(vi, hb, grid)
    ha = blocks(vi, ha, 0, swap_after, ca, wa, pa)
    hb = blocks(vi, hb, 0, swap_after, cb, wb, pb)
    position = int(inverse(window)[cell])
    rows = slice(4 * position, 4 * position + 4)
    input_change = float(1 - _cosine(ha[rows], hb[rows]))
    sa, sb = (ha, ha) if identity else (ha.clone(), hb.clone())
    if not identity:
        sa[rows], sb[rows] = hb[rows], ha[rows]
    outs = [blocks(vi, h, swap_after, swap_after + 1, c, w, p)
            for h, p, c, w in ((ha, pa, ca, wa), (hb, pb, cb, wb), (sa, pa, ca, wa), (sb, pb, cb, wb))]
    order = inverse(window).to(outs[0].device)
    change_a = (1 - _cosine(outs[2], outs[0])).index_select(0, order)
    change_b = (1 - _cosine(outs[3], outs[1])).index_select(0, order)
    replay = max(float((outs[2] - outs[0]).abs().max()), float((outs[3] - outs[1]).abs().max()))
    return dict(a=change_a, b=change_b, input_change=input_change, replay=replay, cell=cell,
                replay_exact=bool(torch.equal(outs[2], outs[0]) and torch.equal(outs[3], outs[1])))


def summarise(result, cell):
    """Swapped cell, the other 15 cells of its window, and the rest of the image."""
    inside = torch.tensor(window_cells(cell), dtype=torch.long)
    outside = torch.tensor([c for c in range(CELLS) if c != cell and c not in set(window_cells(cell))], dtype=torch.long)
    out = dict(cell=cell, input_change=result["input_change"], replay_exact=result["replay_exact"], replay_max=result["replay"])
    for name in ("a", "b"):
        change = result[name]
        out[name] = dict(swapped=float(change[cell]),
                         inside_mean=float(change[inside].mean()), inside_max=float(change[inside].max()),
                         outside_mean=float(change[outside].mean()), outside_max=float(change[outside].max()),
                         outside_above_1e3=int((change[outside] > 1e-3).sum()))
    return out
