"""Frozen per-image selection signals. Rankings are FP32; ties resolve to the smaller cell index."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from .config import hkey


def near_mask(hw, reach: int = 1) -> torch.Tensor:
    """True where two cells of an H x W grid lie within `reach` in Chebyshev distance."""
    h, w = hw
    if h < 1 or w < 1:
        raise ValueError("grid needs positive height and width")
    index = torch.arange(h * w)
    xy = torch.stack([index // w, index % w], -1)
    return (xy[:, None] - xy[None]).abs().amax(-1) <= reach


def _units(x) -> torch.Tensor:
    if x.dim() != 3 or x.size(1) != 4:
        raise ValueError("expected sub-block features [N,4,C]")
    return F.normalize(x.float().flatten(0, 1), dim=-1)


def _finite(*tensors):
    if not all(bool(torch.isfinite(t).all()) for t in tensors):
        raise ValueError("nonfinite signal")


def local_deviation(q, r, hw):
    """Worst sub-block of each cell against every sub-block of the same and the eight neighbouring cells.

    Also returns where the most deviant sub-block finds its best match and each sub-block's distance.
    """
    if q.shape != r.shape:
        raise ValueError("query and reference features must have the same shape")
    n = q.size(0)
    if n != hw[0] * hw[1]:
        raise ValueError("features do not match the grid")
    near = near_mask(hw).to(q.device)
    sim = (_units(q) @ _units(r).T).view(n, 4, n, 4)
    best = sim.masked_fill(~near[:, None, :, None], -torch.inf)
    dev_sub = 1 - best.amax((2, 3))
    _finite(dev_sub)
    worst = dev_sub.argmax(-1)
    position = best.view(n, 4, n * 4).argmax(-1)[torch.arange(n, device=q.device), worst]
    return dev_sub.amax(-1), position // 4, position % 4, dev_sub


def top5_neighbors(q, r, sub_choice):
    """Five most cosine-similar reference sub-blocks of one chosen sub-block per cell, over the whole reference."""
    n = q.size(0)
    if r.size(0) != n or sub_choice.shape != (n,):
        raise ValueError("need one chosen sub-block per cell")
    sim = _units(q).view(n, 4, -1)[torch.arange(n, device=q.device), sub_choice] @ _units(r).T
    cos, pos = sim.topk(5, dim=-1)
    return pos, cos


def concat_deviation(q, r, hw):
    """Same-order sub-block cosines averaged, maximised over the 3x3 cell neighbourhood."""
    n = q.size(0)
    if q.shape != r.shape or n != hw[0] * hw[1]:
        raise ValueError("query and reference features must match each other and the grid")
    sim = (_units(q) @ _units(r).T).view(n, 4, n, 4).diagonal(dim1=1, dim2=3).mean(-1)
    dev = 1 - sim.masked_fill(~near_mask(hw).to(q.device), -torch.inf).amax(1)
    _finite(dev)
    return dev


def merger_deviation(zq, zr, hw):
    """1 minus the best cosine against reference merger rows in the 3x3 cell neighbourhood."""
    if zq.dim() != 2 or zq.shape != zr.shape or zq.size(0) != hw[0] * hw[1]:
        raise ValueError("merger rows must be [N,D] for both images and match the grid")
    sim = F.normalize(zq.float(), dim=-1) @ F.normalize(zr.float(), dim=-1).T
    dev = 1 - sim.masked_fill(~near_mask(hw).to(zq.device), -torch.inf).amax(1)
    _finite(dev)
    return dev


def compare_signal(paired, self, window_inverse):
    """Per-sub-block cosine distance between paired and self pre-aggregation features, worst of the four.

    Inputs are in window order; `window_inverse[c]` is the window row of raster cell c, i.e.
    `window_index.argsort()`. The result is in raster cell order.
    """
    if paired.dim() != 2 or paired.shape != self.shape or paired.size(0) % 4:
        raise ValueError("expected matching [4N,C] features")
    distance = 1 - F.cosine_similarity(paired.float(), self.float(), dim=-1)
    dev = distance.view(-1, 4).index_select(0, window_inverse).amax(-1)
    _finite(dev)
    return dev


def diversity(z, k):
    """E008 DIV with lambda 0: repeatedly take the cell farthest from the chosen set.

    The first pick maximises the nearest-neighbour distance with the diagonal excluded; later picks
    minimise the distance to the chosen set. Equal priorities go to the smaller index.
    """
    if z.dim() != 2 or not 0 < k <= z.size(0):
        raise ValueError("invalid DIV budget")
    unit = F.normalize(z.float(), dim=-1, eps=1e-8)
    distance = 1 - unit @ unit.T
    if not bool(torch.isfinite(distance).all()):
        raise ValueError("nonfinite DIV distance")
    distance.fill_diagonal_(torch.inf)
    priority = distance.amin(0)
    distance.fill_diagonal_(-torch.inf)
    order = []
    for step in range(k):
        cell = int(priority.argmax())
        order.append(cell)
        priority = distance[cell] if not step else torch.minimum(priority, distance[cell])
    return order


def topk_stable(scores, k):
    """Cell indices by descending FP32 score, ties to the smaller index."""
    values = scores.detach().float().reshape(-1).tolist()
    if type(k) is not int or not 0 < k <= len(values):
        raise ValueError("invalid selection budget")
    if not all(map(math.isfinite, values)):
        raise ValueError("nonfinite scores")
    return sorted(range(len(values)), key=lambda i: (-values[i], i))[:k]


def pool_reference(z, hw, rows: int = 4, cols: int = 4):
    """Mean of each equal-area integer bin as one row, anchored at the bin's first cell, bins in row-major order."""
    h, w = hw
    if z.dim() != 2 or z.size(0) != h * w or not (1 <= rows <= h and 1 <= cols <= w):
        raise ValueError("merger rows do not match the grid")
    groups = [[y * w + x for y in range(i * h // rows, (i + 1) * h // rows)
               for x in range(j * w // cols, (j + 1) * w // cols)]
              for i in range(rows) for j in range(cols)]
    index = torch.tensor(groups, dtype=torch.long, device=z.device)
    out = z.index_select(0, index.flatten()).view(len(groups), -1, z.size(1)).float().mean(1).to(z.dtype)
    return out, index[:, 0]


def random_control(sample_id, name, n_cells, exclude, k, seed: int = 42):
    """`k` cells outside `exclude`, drawn without replacement in `e002-control` hash order, returned sorted."""
    cells = set(int(cell) for cell in exclude)
    if not 0 < k <= n_cells - len(cells):
        raise ValueError("not enough cells outside the target for a random control")
    order = sorted(range(n_cells), key=lambda cell: hkey(seed, "e002-control", [sample_id, name, str(cell)]))
    chosen = []
    for cell in order:
        if cell not in cells:
            chosen.append(cell)
            if len(chosen) == k:
                return sorted(chosen)
    raise AssertionError("unreachable")
