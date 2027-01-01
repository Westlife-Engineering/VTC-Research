"""E003 raster-ordered Wide, mixed-bank Wide, and relation-aware routing."""

from dataclasses import dataclass
from math import isfinite, isqrt

import torch
from torch.nn import functional as F


# Northwest, north, northeast, west, east, southwest, south, southeast.
_OFFSETS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


@dataclass(frozen=True)
class Prepared:
    blocks: torch.Tensor
    relations: torch.Tensor | None
    mask: torch.Tensor | None

    def cache_bytes(self):
        """Return the total number of resident tensor bytes for this image."""
        return cache_bytes(self)["total"]


@dataclass(frozen=True)
class Diagnostics:
    """Per-reference arrays in reference order, with raster-ordered query cells."""

    scores: torch.Tensor
    nearest: torch.Tensor     # [R,G,4], flattened reference cell and subpatch index
    center: torch.Tensor      # [R,G,4], content distance at each nearest subpatch
    relation: torch.Tensor    # [R,G,4], unweighted relation distance, zero for Wide
    patch_cost: torch.Tensor  # [R,G,4], total cost at each nearest subpatch
    empty_pairs: torch.Tensor # [R], counts for active relational comparisons


def cache_bytes(prepared):
    """Report resident tensor bytes by component, including the boundary mask."""
    parts = {}
    for name in ("blocks", "relations", "mask"):
        tensor = getattr(prepared, name)
        parts[name] = 0 if tensor is None else tensor.numel() * tensor.element_size()
    return {**parts, "total": sum(parts.values())}


@torch.no_grad()
def prepare(h16, *, relations=True, hw=None):
    """Normalize [G,4,D] per subpatch and optionally cache [G,8] relations."""
    if h16.ndim != 3 or h16.size(1) != 4 or min(h16.shape) < 1:
        raise ValueError("expected nonempty h16[G,4,D]")
    with torch.autocast(device_type=h16.device.type, enabled=False):
        # Keep the normalization layout and epsilon of the E001 Wide path.
        blocks = F.normalize(h16.float().flatten(0, 1), dim=-1).view(h16.shape)
        if not relations:
            return Prepared(blocks, None, None)

        cells = len(blocks)
        if hw is None:
            side = isqrt(cells)
            hw = (side, side)
        height, width = hw
        if min(hw) < 1 or height * width != cells:
            raise ValueError("relation grid must match the number of cells")

        ids = torch.arange(cells, device=blocks.device)
        dy, dx = torch.tensor(_OFFSETS, device=blocks.device).T
        row = ids[:, None] // width + dy
        col = ids[:, None] % width + dx
        mask = (row >= 0) & (row < height) & (col >= 0) & (col < width)
        # Invalid offsets use the center for the gather and are masked in comparisons.
        neighbors = torch.where(mask, row * width + col, ids[:, None])
        centers = F.normalize(blocks.mean(1), dim=-1)
        relation = (centers[:, None] * centers[neighbors]).sum(-1)
        return Prepared(blocks, relation, mask)


def _relation_distance(q, ref):
    """RMS at jointly valid offsets, with per-query mean fill for empty pairs."""
    if q.relations is None or ref.relations is None:
        raise ValueError("prepare query and references with relations=True for R2")
    shared = q.mask[:, None, :] & ref.mask[None, :, :]
    counts = shared.sum(-1)
    diff = q.relations[:, None, :] - ref.relations[None, :, :]
    rms = (diff.square().masked_fill_(~shared, 0).sum(-1) / counts.clamp_min(1)).sqrt()
    valid = counts > 0
    # If even the full reference grid has no neighbors (a one-cell test grid),
    # the relation term has no evidence and contributes zero.
    fallback = rms.sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1)
    return torch.where(valid, rms, fallback), ~valid


def _compare(q, ref, relation_weight, diagnostics):
    cells = len(q.blocks)
    sim = q.blocks.flatten(0, 1) @ ref.blocks.flatten(0, 1).T
    if relation_weight is None:
        # E001 Wide takes the max of similarity first, then subtracts from one.
        if not diagnostics:
            return (1 - sim.amax(dim=-1)).view(cells, 4)
        similarity, nearest = sim.max(dim=-1)
        patch_cost = 1 - similarity
        center = patch_cost
        relation = torch.zeros_like(center)
        empty_pairs = torch.zeros((), dtype=torch.long, device=sim.device)
    else:
        distances, empty = _relation_distance(q, ref)
        center_distances = 1 - sim.view(cells, 4, len(ref.blocks), 4)
        cost = center_distances + relation_weight * distances[:, None, :, None]
        cost = cost.view(cells * 4, -1)
        if not diagnostics:
            return cost.amin(dim=-1).view(cells, 4)
        patch_cost, nearest = cost.min(dim=-1)
        center = center_distances.view(cells * 4, -1).gather(1, nearest[:, None]).squeeze(1)
        query_cells = torch.arange(cells, device=sim.device).repeat_interleave(4)
        relation = distances[query_cells, nearest // 4]
        empty_pairs = empty.sum()
    return (
        patch_cost.view(cells, 4),
        nearest.view(cells, 4),
        center.view(cells, 4),
        relation.view(cells, 4),
        empty_pairs,
    )


def _evaluate(q, refs, *, mixed, relation_weight, diagnostics):
    if not refs:
        raise ValueError("at least one reference is required")
    if any(ref.blocks.shape[-1] != q.blocks.shape[-1] or ref.blocks.device != q.blocks.device
           for ref in refs):
        raise ValueError("query and reference subpatch widths and devices must agree")
    with torch.autocast(device_type=q.blocks.device.type, enabled=False):
        compared = [_compare(q, ref, relation_weight, diagnostics) for ref in refs]
        if diagnostics:
            patches, nearest, center, relation, empty = map(torch.stack, zip(*compared))
        else:
            patches = torch.stack(compared)
        scores = patches.amin(0).amax(-1) if mixed else patches.amax(-1).amin(0)
        if diagnostics:
            return Diagnostics(scores, nearest, center, relation, patches, empty)
        return scores


def _relation_weight(mode, weight):
    if mode not in ("wide", "mixed", "r2"):
        raise ValueError(f"unknown routing mode {mode!r}")
    if mode != "r2":
        return None
    if not isfinite(weight) or weight < 0:
        raise ValueError("R2 weight must be nonnegative and finite")
    # Exact Wide replay, also valid for prepared features without relations.
    return None if weight == 0 else weight


@torch.no_grad()
def score(q, refs, mode, weight=0.25):
    """Return FP32, raster-ordered anomaly scores on the prepared device."""
    return _evaluate(q, refs, mixed=mode == "mixed", relation_weight=_relation_weight(mode, weight),
                     diagnostics=False)


@torch.no_grad()
def diagnose(q, refs, mode, weight=0.25):
    """Retain each subpatch's nearest match, with ties resolved by reference raster order."""
    return _evaluate(q, refs, mixed=mode == "mixed", relation_weight=_relation_weight(mode, weight),
                     diagnostics=True)


def select(scores, k):
    """Take the top K scores (low cell index wins ties) and restore raster order."""
    if scores.ndim != 1 or not isinstance(k, int) or not 1 <= k <= len(scores):
        raise ValueError("expected one-dimensional scores and 1 <= k <= number of cells")
    return scores.argsort(descending=True, stable=True)[:k].sort().values
