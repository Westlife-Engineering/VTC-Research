"""FP32 feature search against a product normal library, generalised from E006 features6.py.

Every grid-dependent constant of E006 (576, 2304, 24) becomes the cell count N of the
product. The arithmetic, chunk boundaries of the merger search and tie rules are unchanged.
"""
from __future__ import annotations

import hashlib
import math

import torch
from torch.nn import functional as F

from .common import BANK_BLOCK, EPS, NEIGHBORS

MERGER_BLOCK = BANK_BLOCK
LAYER_IMAGE_CHUNK = 2  # normal images per GEMM chunk in the layer search (2 images = E006's 4608 rows)


def normalize(x):
    return F.normalize(x.float(), dim=-1, eps=EPS)


def tensor_hash(x):
    data = x.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(memoryview(data).tobytes()).hexdigest()


def unit_rows(raw, block=MERGER_BLOCK):
    """Normalise a stacked raw bank row by row block, exactly as the E006 Bank."""
    return torch.cat([normalize(b) for b in raw.split(block)])


@torch.inference_mode()
def stable_neighbors(x, normal, k=NEIGHBORS, block=MERGER_BLOCK):
    """Global stable ordering by (clamped FP32 distance, reference order, row)."""
    assert k <= len(normal) and x.dtype == normal.dtype == torch.float32, "bad search input"
    values = indices = None
    best = x.new_full((len(x),), -torch.inf)
    for i, bank in enumerate(normal.split(block)):
        product = x @ bank.T
        best = torch.maximum(best, product.amax(dim=1))
        dist = 1.0 - product.clamp_(-1, 1)
        pos = torch.argsort(dist, dim=1, stable=True)[:, :k].contiguous()
        vals = dist.gather(1, pos)
        pos.add_(i * block)
        if indices is None:
            values, indices = vals, pos
        else:
            # Earlier chunks precede later chunks in every equal-distance run.
            joined = torch.cat((values, vals), dim=1)
            order = torch.argsort(joined, dim=1, stable=True)[:, :k]
            indices = torch.cat((indices, pos), dim=1).gather(1, order)
            values = joined.gather(1, order)
    a0 = 1.0 - best.clamp(-1, 1)
    assert torch.equal(a0, values[:, 0]) and torch.isfinite(values).all(), "NN merge drift"
    return a0, values, indices


@torch.inference_mode()
def patch_scores(q, bank, cells, *, images=LAYER_IMAGE_CHUNK, template=False):
    """4*cells query patches; nearest cosine distance over every reference patch.

    Four consecutive query rows are the 2x2 patches of one cell; the cell takes the maximum.
    ``bank`` holds raw BF16 reference rows on the same device; each GEMM chunk is normalised
    in FP32 (a row-wise operation, so chunking does not change a value). With ``template``
    the first reference image (its 4*cells rows) also yields the maximum cosine per cell,
    E006's block-16 template for AP192.
    """
    q = normalize(q)
    assert q.shape[0] == 4 * cells and bank.device == q.device, "query patch count or device"
    best = q.new_full((len(q),), -torch.inf)
    ref = None
    chunk = max(images * 4 * cells, 4608)
    for part, raw in enumerate(bank.split(chunk)):
        b = normalize(raw) if raw.dtype != torch.float32 else raw
        sim = q @ b.T
        best = torch.maximum(best, sim.amax(dim=1))
        if part == 0 and template:
            assert b.shape[0] >= 4 * cells, "split template"
            ref = sim[:, : 4 * cells].reshape(-1, 4, 4 * cells).amax(dim=(1, 2)).clamp(-1, 1)
        del sim, b
    return (1.0 - best.clamp(-1, 1)).reshape(-1, 4).amax(dim=1), ref


@torch.inference_mode()
def loo_distances(normal, rows, block=MERGER_BLOCK):
    """Remove every row of the probe image; never just a diagonal or same-position row."""
    assert normal.size(0) % rows == 0 and normal.size(0) >= 2 * rows, "short LOO bank"
    out = []
    for i, x in enumerate(normal.split(rows)):
        best = x.new_full((rows,), -torch.inf)
        for j, b in enumerate(normal.split(block)):
            scores = x @ b.T
            start = max(0, i * rows - j * block)
            stop = min(len(b), (i + 1) * rows - j * block)
            if stop > start:
                scores[:, start:stop] = -torch.inf
            best = torch.maximum(best, scores.amax(1))
        out.append(1.0 - best.clamp(-1, 1))
    return torch.stack(out)


def local_stats(loo, side, shape):
    """Population mean and standard deviation of the LOO distance over every bank image and
    every cell of the clipped square window, separately for each grid position."""
    height, width = shape
    assert loo.ndim == 2 and loo.shape[1] == height * width, "bad window"
    x = loo.cpu().reshape(-1, height, width)
    r = side // 2
    pairs = []
    for y in range(height):
        for i in range(width):
            v = x[:, max(0, y - r):y + r + 1, max(0, i - r):i + r + 1]
            sd, mu = torch.std_mean(v, unbiased=False)
            pairs.append(torch.stack((mu, sd)))
    return torch.stack(pairs, dim=1).contiguous()  # (2, N): mean, std


@torch.inference_mode()
def leave_image_out(x):
    """For a pair of distinct images one GEMM updates both directed maxima (E006 normal_support)."""
    assert x.dtype == torch.float32 and x.ndim == 3 and 2 <= len(x) <= 32, "bank"
    best = torch.full(x.shape[:2], -torch.inf, dtype=x.dtype, device=x.device)
    for i in range(len(x)):
        for j in range(i):
            gram = x[i] @ x[j].T
            torch.maximum(best[i], gram.amax(dim=1), out=best[i])
            torch.maximum(best[j], gram.amax(dim=0), out=best[j])
            del gram
    assert torch.isfinite(best).all(), "incomplete similarity"
    return (1 - best.clamp(-1, 1)).reshape(len(x), -1, 4).amax(dim=2).cpu().numpy()


@torch.inference_mode()
def residual_profile(x, bank, indices, neighbors):
    """D1: subtract the mean of the nearest normal rows, renormalise, keep the directed Gram."""
    first = indices[:, :neighbors]
    lo, hi = torch.aminmax(first)
    assert lo.item() >= 0 and hi.item() < len(bank), "nearest-neighbor index outside the bank"
    total = torch.zeros_like(x)
    for j in range(neighbors):
        total.add_(bank.index_select(0, first[:, j]))
    residual = x - total / neighbors
    norms = torch.linalg.vector_norm(residual, dim=1, keepdim=True)
    fallback = norms < EPS
    direction = torch.where(fallback, x, residual / norms.clamp_min(EPS))
    sim = direction @ direction.T
    return (1.0 - sim).cpu().numpy(), sim.cpu().numpy(), int(fallback.sum().item())


def window_cells(height, width, window=4):
    """Vision-tower cell order: 4x4-cell windows row-major, cells row-major inside a window."""
    out = []
    for wy in range(0, height, window):
        for wx in range(0, width, window):
            for dy in range(window):
                for dx in range(window):
                    y, x = wy + dy, wx + dx
                    if y < height and x < width:
                        out.append(y * width + x)
    return out


def scaled(value, reference, target):
    """Carry a 192-step position or count to a per-image budget, in exact integer arithmetic."""
    return int((value * target + reference // 2) // reference)
