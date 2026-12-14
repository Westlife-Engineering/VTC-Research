"""E005 selection only. The caller keeps original embeddings and M-RoPE positions."""

import math

import torch
from torch.nn import functional as F


def _normalize(rows):
    rows = rows.float()
    if not torch.isfinite(rows).all():
        raise ValueError("non-finite feature")
    return F.normalize(rows, dim=1, eps=1e-8)


def _anomaly(v, bank):
    """Exact nearest normal feature over all images and positions of one product."""
    if (not isinstance(bank, torch.Tensor) or bank.ndim != 2 or not bank.is_floating_point()
            or not bank.size(0) or bank.size(1) != v.size(1) or bank.device != v.device):
        raise ValueError("expected a nonempty floating bank [M,H] on the query device")
    best = v.new_full((len(v),), -torch.inf)
    for block in bank.split(2048):
        best = torch.maximum(best, (v @ _normalize(block).T).amax(dim=1))
    return 1.0 - best.clamp(-1, 1)


def _neighbors(side, device):
    ids = torch.arange(side * side, device=device)
    y, x = ids // side, ids % side
    return ((y[:, None] - y).abs() <= 1) & ((x[:, None] - x).abs() <= 1)


@torch.inference_mode()
def select(x, k, method, lam=0., bank=None, *, trace_scale=False):
    """Select k rows in greedy order. Sort the returned indices before LLM entry.

    x holds one row-major square image of merger outputs [N,H]. AN, ST and DY
    require raw normal merger outputs [M,H]. SP uses constant one instead.
    Trace pivots are the winning priorities. Other trace keys distinguish the
    input anomaly map from coverage at the instant each winner was chosen.
    """
    if method not in ("V", "AN", "ST", "DY", "SP"):
        raise ValueError("unknown method")
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or not x.is_floating_point():
        raise ValueError("expected floating features [N,H]")
    n, width = x.shape
    side = math.isqrt(n)
    if side < 2 or side * side != n or not width or type(k) is not int or not 0 < k <= n:
        raise ValueError("expected square grid of side >=2, H>0 and 1<=k<=N")
    if not math.isfinite(lam) or lam < 0 or (method in ("V", "AN") and lam != 0):
        raise ValueError("lambda must be finite and nonnegative, zero for V and AN")
    if method in ("V", "SP") and bank is not None:
        raise ValueError("V and SP do not use a normal bank")
    with torch.autocast(device_type=x.device.type, enabled=False):
        v = _normalize(x)
        if method in ("AN", "ST", "DY"):
            a = _anomaly(v, bank)
        else:
            a = v.new_full((n,), float(method == "SP"))
        if method == "AN":
            order = torch.argsort(a, descending=True, stable=True)[:k]
            return order, dict(pivots=a[order], anomaly=a)

        gram = v @ v.T
        dist = 1.0 - gram
        dist.fill_diagonal_(torch.inf)
        diversity = dist.amin(dim=0)
        dist.fill_diagonal_(-torch.inf)
        dynamic = method in ("DY", "SP")
        if dynamic:
            contribution = gram.clamp_min(0) * _neighbors(side, v.device) * a[:, None]
        covered = v.new_zeros(n)
        order = torch.empty(k, dtype=torch.long, device=v.device)
        pivots = v.new_empty(k)
        covered_at_pick = v.new_empty(k)
        snapshots = {}
        for step in range(k):
            if trace_scale and step in (0, 32, 64, 191):
                # These tensors are replaced, never mutated, after the pick.
                snapshots[str(step)] = diversity
            priority = diversity + lam * (a - covered).clamp_min(0)
            # argmax breaks ties in raster order. The -inf diagonal excludes winners.
            idx = priority.argmax().view(1)
            order[step:step+1] = idx
            pivots[step:step+1] = priority.index_select(0, idx)
            covered_at_pick[step:step+1] = covered.index_select(0, idx)
            row = dist.index_select(0, idx)[0]
            diversity = row if step == 0 else torch.minimum(diversity, row)
            if dynamic:
                covered = torch.maximum(covered, contribution.index_select(0, idx)[0])
        trace = dict(pivots=pivots, covered_at_pick=covered_at_pick)
        if snapshots:
            # Exclude selected rows (-inf) in the evaluator using selection_order.
            trace["diversity_before_pick"] = {
                step: d.masked_fill(d == -torch.inf, 0.) for step, d in snapshots.items()
            }
        if method in ("ST", "DY"):
            trace["anomaly"] = a
        return order, trace
