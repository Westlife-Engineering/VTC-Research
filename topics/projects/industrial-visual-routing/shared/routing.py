"""Deterministic routing, independent from the decoder and the scoring code."""

from __future__ import annotations
import hashlib
from functools import lru_cache
import numpy as np
import torch
from torch.nn import functional as F
from scipy.fft import dctn
from s2prune import allocation as alloc

EPS = 1.0e-10
GRID = 24


def seed(key, s=42):
    return int.from_bytes(hashlib.sha256(f"{s}|{key}".encode()).digest()[:8], "big")


def rng(key, s=42):
    return np.random.default_rng(seed(key, s))


def order_by_hash(key, ids):
    return sorted(ids, key=lambda x: seed(f"{key}|{x}"))


def divorder(gram, k):
    """Maximise distance to the selected set. Self distance excluded at initialisation."""
    n = gram.size(0)
    assert 0 < k <= n
    dist = 1.0 - gram
    dist.fill_diagonal_(float("inf"))
    score = dist.amin(dim=0)
    dist.fill_diagonal_(-float("inf"))
    order = torch.empty(k, dtype=torch.long, device=gram.device)
    pivots = torch.empty(k, dtype=torch.float32, device=gram.device)
    for i in range(k):
        idx = torch.argmax(score).view(1)
        order[i : i + 1] = idx
        pivots[i : i + 1] = score.index_select(0, idx)
        d = dist.index_select(0, idx)[0]
        score = d if i == 0 else torch.minimum(score, d)
    return order, dict(pivots=pivots)


def dpporder(kernel, k):
    """Greedy fast MAP, pivoted Cholesky. Do not silently duplicate a saturated pivot."""
    n = kernel.shape[0]
    assert 0 < k <= n and kernel.dtype == torch.float32
    z = kernel.new_empty(k, n)
    diag = kernel.diagonal().clone()
    order = torch.empty(k, dtype=torch.long, device=kernel.device)
    pivots = kernel.new_empty(k)
    low = kernel.new_zeros(k)
    for i in range(k):
        j = diag.argmax().view(1)
        order[i : i + 1] = j
        pivot = diag.index_select(0, j)
        pivots[i : i + 1] = pivot
        row = kernel.index_select(0, j)[0]
        if i:
            coefs = z[:i].index_select(1, j)[:, 0]
            row = row - torch.mv(z[:i].t(), coefs)
        vec = row * torch.rsqrt(pivot.clamp_min(EPS)) * (pivot > EPS)
        z[i].copy_(vec)
        diag.sub_(vec.square())
        # Previous -inf entries never participate in the finite minimum.
        idx = order[: i + 1]
        diag.index_fill_(0, idx, 0.0)
        low[i] = diag.amin()
        diag.clamp_min_(0.0)
        diag.index_fill_(0, idx, -float("inf"))
    return order, dict(
        pivots=pivots,
        negative_min=low.min(),
        negative_steps=(low < 0).sum(),
        degenerate_steps=(pivots <= EPS).sum(),
        epsilon=EPS,
    )


def diversity(x, k, method, query=None, negative=False):
    # The text vector is the average over the question *before* L2 normalisation.
    v = F.normalize(x.float(), dim=1, eps=1e-8)
    gram = v @ v.T
    if method == "V":
        return divorder(gram, k)
    if method == "Q":
        a = v @ F.normalize(query.float(), dim=0, eps=1e-8)
        if negative:
            a = -a
        span = a.max() - a.min()
        rel = torch.where(span <= EPS, torch.ones_like(a), (a - a.min()) / span.clamp_min(EPS))
    elif method == "N":
        rel = torch.ones_like(gram[0])
    else:
        raise ValueError(method)
    ids, trace = dpporder(rel[:, None] * gram * rel[None, :], k)
    trace["relevance"] = rel
    if method == "Q":
        trace["raw_range"] = torch.stack((a.min(), a.max()))
    return ids, trace


@lru_cache(None)
def regions(g):
    return tuple(alloc.build_coarse_regions(GRID, GRID, g, g))


@lru_cache(None)
def as_indices(rect):
    r0, r1, c0, c1 = rect
    return np.array([24 * y + x for y in range(r0, r1) for x in range(c0, c1)], np.int64)


@lru_cache(None)
def cells(rect, b):
    return tuple(alloc.recursive_region_cells(rect, b))


def equal_quota(k, g, key):
    base, rem = divmod(k, g * g)
    extra = set(order_by_hash(key, range(g * g))[:rem])
    return [base + int(i in extra) for i in range(g * g)]


def power_ratios(gray):
    coeff = dctn(gray.astype(np.float64), type=2, norm="ortho")
    h, w = coeff.shape
    power = coeff**2
    power[0, 0] = 0
    ac = power.sum()
    if ac <= 1.0e-16:
        return 0.0, 0.0
    # Use integer arithmetic for equality at the diagonal.
    high = np.arange(h)[:, None] * w + np.arange(w) * h >= h * w
    return float(power[high].sum() / ac), float(ac / (ac + coeff[0, 0] ** 2))


def regional_signal(image, g, signal):
    reg = regions(g)
    if signal == "lap":
        return alloc.laplacian_region_complexity(image, reg, 24, 24)
    gray = np.asarray(image.convert("L"), np.float32)
    h, w = gray.shape
    scores = []
    for r0, r1, c0, c1 in reg:
        x = gray[round(r0 * h / 24) : round(r1 * h / 24), round(c0 * w / 24) : round(c1 * w / 24)]
        assert x.size
        if signal == "gray":
            s = float(np.var(x, dtype=np.float64))
        elif signal == "hf":
            s = power_ratios(x)[0]
        else:
            raise ValueError(signal)
        scores.append(s)
    raw = np.array(scores, dtype=np.float32)
    return raw, (raw - raw.min()) / max(float(np.ptp(raw)), alloc.FP32_EPS)


def erc_route(scores, image, key, k, g, mode, trial=42):
    if mode == "A":
        return torch.argsort(scores, descending=True, stable=True)[:k], {}
    reg = regions(g)
    meta = {"grid": g}
    if mode == "B":
        quota = equal_quota(k, g, key)
    else:
        signal = {"G": "gray", "H": "hf"}.get(mode, "lap")
        raw, norm = regional_signal(image, g, signal)
        meta.update(raw_complexity=raw, signal=signal)
        quota = alloc.largest_remainder_allocation(
            norm, [len(as_indices(a)) for a in reg], k, minimum=1
        )
    meta["region_budgets"] = quota
    a = scores.detach().cpu().numpy()
    gen = rng(key, trial)
    positions = []
    for area, b in zip(reg, quota):
        if mode == "L":
            idx = as_indices(area)
            positions.extend(idx[np.argsort(-a[idx], kind="stable")[:b]].tolist())
        else:
            for rect in cells(area, b):
                idx = as_indices(rect)
                pos = gen.integers(len(idx)) if mode == "R" else a[idx].argmax()
                positions.append(int(idx[pos]))
    return torch.tensor(positions, dtype=torch.long, device=scores.device), meta


UNIFORM = [24 * y + x for y in range(24) for x in range(24) if x % 3 == 2 * (y % 2)]


def blocks(image, key, count, mode):
    # Each selected block contributes 16 rows instead of four.
    q = {4: 2, 9: 3}[count]
    per = 6 // q
    vals = regional_signal(image, 6, "lap")[0] if mode == "L" else None
    chosen = []
    for y in range(0, 6, per):
        for x in range(0, 6, per):
            candidates = [6 * yy + xx for yy in range(y, y + per) for xx in range(x, x + per)]
            if mode == "L":
                chosen.append(max(candidates, key=lambda z: vals[z]))
            else:
                chosen.append(order_by_hash(key, candidates)[0])
    return sorted(chosen), vals


def dct_matrix(n, device):
    i = torch.arange(n, device=device, dtype=torch.float64)
    mat = torch.cos(torch.pi / n * i[:, None] * (i + 0.5)) * (2 / n) ** 0.5
    mat[0] *= 2**-0.5
    return mat.float()


def block_values(v, kind):
    """v is [block,row,col,channel]. Always transform spatial axes only."""
    if kind == "P":
        return v.float().reshape(-1, 2, 2, 2, 2, v.size(-1)).mean((2, 4))
    assert kind == "D"
    # P = D[:2].T D[:2] is the FP32 orthogonal low-pass projection.
    d = dct_matrix(4, v.device)[:2]
    low = (d.T @ d)[::2]
    return torch.einsum("ai,bijd,cj->bacd", low, v.float(), low)


def encode_blocks(x, selected, kind):
    by_block = x.reshape(6, 4, 6, 4, -1).permute(0, 2, 1, 3, 4).reshape(36, 4, 4, -1)
    spatial = (
        torch.arange(576, device=x.device).reshape(6, 4, 6, 4).permute(0, 2, 1, 3).reshape(36, 4, 4)
    )
    keep = torch.tensor(selected, device=x.device, dtype=torch.long)
    remain = torch.tensor(
        [b for b in range(36) if b not in selected], device=x.device, dtype=torch.long
    )
    focus = spatial[keep].flatten()
    anchors = spatial[remain, ::2, ::2].flatten()
    reprs = block_values(by_block[remain], kind).to(x.dtype).reshape(-1, x.size(-1))
    idx = torch.cat([focus, anchors])
    values = torch.cat([x.index_select(0, focus), reprs])
    ix = idx.argsort()
    return idx[ix], values[ix], focus


def swap_target(idx, s, key, which):
    """Dev only. The same background positions are removed from both arms."""
    assert s["split"] == "dev"
    mass = np.zeros(576)
    ids, value = s["target"]
    mass[ids] = value
    arr = idx.tolist()
    bg = sorted(i for i in arr if mass[i] <= 1e-10)
    left = sorted(set(range(576)) - set(arr))
    miss = sorted([i for i in left if mass[i] > 1e-10], key=lambda i: (-mass[i], i))
    n = min(8, len(bg), len(miss))
    add = miss[:n] if which == "target" else rng(key).choice(left, n, replace=False).tolist()
    out = sorted((set(arr) - set(bg[:n])) | set(add))
    assert len(out) == len(arr)
    return torch.tensor(out, device=idx.device), dict(
        removed=bg[:n],
        added=add,
        eligible=n,
        missing=len(miss),
        exclude="" if n else ("no-background" if not bg else "no-missed-cell"),
    )
