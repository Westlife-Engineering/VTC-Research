"""Z4. One fixed partition per window cell for a whole local segment.

Group zero is the singleton or the pair containing slot zero. Group one
contains the remaining slots. Rows keep window order between cells.
"""
from functools import lru_cache
import hashlib
import math

import torch


CELLS = 576
ROWS = 4 * CELLS
SHORT = 2 * CELLS
MODES = ("a", "f", "r", "p", "q", "w")
# Each permutation lists the two groups in order, sorted within each group.
SINGLE = ((0, 1, 2, 3), (1, 0, 2, 3), (2, 0, 1, 3), (3, 0, 1, 2))
PAIRS = ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2))
TOL = 2e-5


def _require(ok, reason):
    if not ok:
        raise ValueError("Z4 groups: " + reason)


def _layout(mode, layer):
    _require(mode in MODES[1:] and type(layer) is int and layer in (8, 16), "mode or layer")
    return (PAIRS, 2) if mode in ("p", "q") else (SINGLE, 1)


@lru_cache(maxsize=4)
def _blind(layer, count):
    return tuple(int.from_bytes(hashlib.sha256(f"Z4-{layer}-{i}".encode("ascii")).digest(),
                                "big") % count for i in range(CELLS))


class Groups:
    def __init__(self, choices, layout, split):
        self.split = split
        device = choices.device
        order = torch.tensor(layout, device=device).index_select(0, choices)
        cells = torch.arange(CELLS, device=device)[:, None]
        rows = order + 4 * cells
        self._rows = rows.flatten()
        self._first = torch.stack((rows[:, 0], rows[:, split]), 1).flatten()
        inverse = [[int(perm.index(s) >= split) for s in range(4)] for perm in layout]
        labels = torch.tensor(inverse, device=device).index_select(0, choices)
        self._labels = (labels + 2 * cells).flatten()

    def _means(self, x):
        _require(x.ndim == 2 and x.size(0) == ROWS and x.size(1) > 0 and x.dtype == torch.bfloat16,
                 "full BF16 rows")
        rows = x.index_select(0, self._rows).reshape(CELLS, 4, -1).float()
        if self.split == 2:
            return rows.reshape(SHORT, 2, -1).mean(1)
        return torch.stack((rows[:, 0], rows[:, 1:].mean(1)), 1).flatten(0, 1)

    def reduce(self, x):
        return self._means(x).bfloat16()

    def expand(self, y):
        _require(y.size(0) == SHORT, "short rows")
        return y.index_select(0, self._labels)

    def pick(self, x):
        _require(x.size(0) == ROWS, "full rows")
        return x.index_select(0, self._first)

    def restore(self, x, y0, y1):
        _require(x.ndim == 2 and x.size(0) == ROWS and y0.shape == y1.shape == (SHORT, x.size(1))
                 and x.dtype == y0.dtype == y1.dtype == torch.bfloat16, "restore shapes or dtype")
        delta = self.expand(y1.float() - y0.float())
        # Preserve the input bit pattern even for -0.0 in unchanged channels.
        return torch.where(delta == 0, x, (x.float() + delta).bfloat16())


def _pair_error(v):
    # Two-point SSE equals half the squared distance.
    return torch.stack([((v[:, a] - v[:, b]).square().sum(1) +
                         (v[:, c] - v[:, d]).square().sum(1)) * .5
                        for a, b, c, d in PAIRS], 1)


def _reference(v, layout, split):
    """Enumerate SSE directly about group means, independent of selection."""
    def error(slots):
        rows = v[:, slots, :]
        return (rows - rows.mean(1, keepdim=True)).square().sum((1, 2))
    if split == 1:
        return torch.stack([error(p[1:]) for p in layout], 1)
    return torch.stack([error(p[:2]) + error(p[2:]) for p in layout], 1)


def _audit(group, x, v, choices, layout, mode, layer):
    # Reconstruct the complete source order, group identities and anchors on CPU.
    ids = choices.tolist()
    expected = [[4*i + s for s in layout[k]] for i, k in enumerate(ids)]
    anchors = [row[j] for row in expected for j in (0, group.split)]
    labels = [2*i + int(row.index(4*i + s) >= group.split)
              for i, row in enumerate(expected) for s in range(4)]
    actual = group.expand(torch.arange(SHORT, device=x.device)).tolist()
    picked = group.pick(torch.arange(ROWS, device=x.device)).tolist()
    _require(group._rows.reshape(CELLS, 4).tolist() == expected and actual == labels
             and picked == anchors, "wrong slots or cross-cell movement")

    cell = (v - v.mean(1, keepdim=True)).square().sum((1, 2))
    candidate = _reference(v, layout, group.split)
    best = candidate.amin(1)
    selected = candidate.gather(1, choices[:, None]).squeeze(1)
    mean = group._means(x)
    rounded = group.reduce(x)
    _require(torch.equal(rounded.view(torch.int16), mean.bfloat16().view(torch.int16)),
             "BF16 rounding")
    full = group.expand(mean).reshape_as(v)
    bf = group.expand(rounded).float().reshape_as(v)
    grouped = (v - full).square().sum((1, 2))
    quant = (bf - full).square().sum((1, 2))
    after = (v - bf).square().sum((1, 2))
    # A tie in FP32 can change the argmin under the independent calculation.
    scale = cell.clamp_min(1e-30)
    mismatch = (selected - grouped).abs() / scale
    gap = (selected - best) / scale
    residual = (after - grouped - quant).abs() / (cell + quant).clamp_min(1e-30)
    values = torch.stack((cell.sum(), grouped.sum(), best.sum(), quant.sum(), after.sum(),
                          gap.max(), mismatch.max(), residual.max(), (gap <= TOL).sum())).tolist()
    stats = dict(mode=mode, layer=layer, width=x.size(1), choices=ids,
                 choices_sha256=hashlib.sha256(bytes(ids)).hexdigest(),
                 slots=[sum(1 for i in ids if s in layout[i][:group.split]) for s in range(4)],
                 checked_rows=len(actual), cell_sse=values[0], group_sse=values[1],
                 optimal_sse=values[2], quant_sse=values[3], rounded_sse=values[4],
                 max_gap=values[5], max_mismatch=values[6], max_residual=values[7],
                 optimal_cells=int(values[8]))
    validate(stats, mode, layer)
    return stats


def choose(x, mode, layer, audit=True):
    """Partition one image at segment entry. Disable evidence collection for timing."""
    layout, split = _layout(mode, layer)
    _require(x.ndim == 2 and x.size(0) == ROWS and x.size(1) > 0 and x.dtype == torch.bfloat16,
             "segment BF16 rows")
    v = x.reshape(CELLS, 4, -1).float()
    if mode in ("r", "q"):
        choices = torch.tensor(_blind(layer, len(layout)), device=x.device)
    elif mode == "p":
        choices = _pair_error(v).argmin(1)
    else:
        choices = (v - v.mean(1, keepdim=True)).square().sum(2).argmax(1)
    group = Groups(choices, layout, split)
    return group, _audit(group, x, v, choices, layout, mode, layer) if audit else {}


def validate(stats, mode, layer):
    """Recheck JSON evidence on CPU. Quantization SSE counts full-row multiplicity."""
    layout, split = _layout(mode, layer)
    _require(stats["mode"] == mode and stats["layer"] == layer and stats["checked_rows"] == ROWS
             and type(stats["width"]) is int and stats["width"] > 0, "metadata")
    ids = stats["choices"]
    _require(type(ids) is list and len(ids) == CELLS and
             all(type(k) is int and 0 <= k < len(layout) for k in ids)
             and hashlib.sha256(bytes(ids)).hexdigest() == stats["choices_sha256"], "choices")
    if mode in ("r", "q"):
        _require(tuple(ids) == _blind(layer, len(layout)), "blind partition")
    counts = [ids.count(i) for i in range(4)]
    slots = [sum(counts[i] for i, row in enumerate(layout) if s in row[:split]) for s in range(4)]
    _require(stats["slots"] == slots, "slot counts")
    keys = ("cell_sse", "group_sse", "optimal_sse", "quant_sse", "rounded_sse",
            "max_gap", "max_mismatch", "max_residual", "optimal_cells")
    out = {key: stats[key] for key in keys}
    _require(all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in out.values()),
             "invalid error")
    cell, grouped, best = out["cell_sse"], out["group_sse"], out["optimal_sse"]
    _require(best <= grouped + TOL * cell and grouped <= (1 + TOL) * cell
             and out["max_mismatch"] <= TOL and out["max_residual"] <= TOL
             and math.isclose(grouped + out["quant_sse"], out["rounded_sse"], rel_tol=TOL),
             "SSE consistency")
    n = out["optimal_cells"]
    _require(type(n) is int and n <= CELLS and (n == CELLS) == (out["max_gap"] <= TOL)
             and out["max_gap"] <= 1 + TOL, "optimal cell count")
    _require(mode in ("r", "q") or (n == CELLS and abs(grouped - best) <= 2 * TOL * cell),
             "nonoptimal selection")
    out.update({f"slot{i}": slots[i] for i in range(4)})
    out.update({f"choice{i}": counts[i] for i in range(4)})
    return out
