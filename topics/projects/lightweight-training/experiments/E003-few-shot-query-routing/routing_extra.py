"""E003 formal routing controls and separately supervised reference weights."""

from dataclasses import dataclass, replace
from hashlib import sha256
from math import isfinite, isqrt
import random

import torch
from torch import nn
from torch.nn import functional as F

import routing


@dataclass(frozen=True)
class Periphery:
    centers: torch.Tensor
    neighbors: torch.Tensor
    mask: torch.Tensor
    hw: tuple[int, int]

    def cache_bytes(self):
        return sum(t.numel() * t.element_size() for t in (self.centers, self.neighbors, self.mask))


@dataclass(frozen=True)
class ShuffledRelations:
    prepared: routing.Prepared
    permutation: tuple[int, ...]
    singletons: tuple[int, ...]


@dataclass(frozen=True)
class Diagnostics:
    scores: torch.Tensor
    per_ref: torch.Tensor
    nearest: torch.Tensor
    center: torch.Tensor
    relation: torch.Tensor
    patch_cost: torch.Tensor
    empty_pairs: torch.Tensor
    ref_weights: torch.Tensor | None = None
    periphery_nearest: torch.Tensor | None = None
    periphery_minimum: torch.Tensor | None = None


@dataclass(frozen=True)
class MatchComparison:
    wide: routing.Diagnostics
    r2: routing.Diagnostics
    nearest_changed: torch.Tensor
    wide_selected: torch.Tensor
    r2_selected: torch.Tensor
    intersection: torch.Tensor
    jaccard: torch.Tensor
    wide_boundary_rate: torch.Tensor
    r2_boundary_rate: torch.Tensor


@dataclass(frozen=True)
class R3Inputs:
    distances: torch.Tensor  # [R,G]
    features: torch.Tensor   # [R,G,4]: content, relation, periphery, second-best gap
    worst_patch: torch.Tensor
    nearest: torch.Tensor
    second: torch.Tensor
    empty_pairs: torch.Tensor

    def without_geometry(self):
        """Keep R2 candidates and distances, zeroing only the geometry inputs."""
        features = self.features.clone()
        features[..., 1:3] = 0
        return replace(self, features=features)


def _grid(prepared, hw):
    cells = len(prepared.blocks)
    if hw is None:
        side = isqrt(cells)
        hw = (side, side)
    height, width = hw
    if min(hw) < 1 or height * width != cells:
        raise ValueError("grid must match the number of prepared cells")
    return height, width


@torch.no_grad()
def prepare_periphery(prepared, *, hw=None):
    """Prebuild normalized cell centers and raster neighbors for appearance controls."""
    hw = height, width = _grid(prepared, hw)
    device = prepared.blocks.device
    with torch.autocast(device_type=device.type, enabled=False):
        centers = F.normalize(prepared.blocks.mean(1), dim=-1)
    ids = torch.arange(len(centers), device=device)
    dy, dx = torch.tensor(routing._OFFSETS, device=device).T
    row = ids[:, None] // width + dy
    col = ids[:, None] % width + dx
    mask = (row >= 0) & (row < height) & (col >= 0) & (col < width)
    neighbors = torch.where(mask, row * width + col, ids[:, None])
    return Periphery(centers, neighbors, mask, hw)


@torch.no_grad()
def shuffle_relations(prepared, support_id, *, seed=42, hw=None):
    """Derange entire relation vectors within identical geometric boundary types."""
    if prepared.relations is None:
        raise ValueError("prepare reference relations before shuffling")
    height, width = _grid(prepared, hw)
    groups = {}
    for i in range(height * width):
        row, col = divmod(i, width)
        boundary = tuple(0 <= row + dy < height and 0 <= col + dx < width
                         for dy, dx in routing._OFFSETS)
        groups.setdefault(boundary, []).append(i)

    digest = sha256(f"{seed}/{support_id}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest, "big"))
    permutation = list(range(height * width))
    singletons = []
    for group in groups.values():
        if len(group) == 1:
            singletons.extend(group)
            continue
        rng.shuffle(group)
        for old, new in zip(group, group[1:] + group[:1]):
            permutation[old] = new

    order = torch.tensor(permutation, device=prepared.blocks.device)
    moved = replace(prepared, relations=prepared.relations.index_select(0, order))
    return ShuffledRelations(moved, tuple(permutation), tuple(sorted(singletons)))


def _periphery_distance(q, ref):
    # Compute the high-dimensional similarities once, then look up matching offsets.
    similarity = q.centers @ ref.centers.T
    shared = q.mask[:, None, :] & ref.mask[None, :, :]
    costs = 1 - similarity[q.neighbors[:, None, :], ref.neighbors[None, :, :]]
    counts = shared.sum(-1)
    valid = counts > 0
    distance = costs.masked_fill_(~shared, 0).sum(-1) / counts.clamp_min(1)
    fallback = distance.sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1)
    return torch.where(valid, distance, fallback), ~valid


def _peripheries(q, refs, hw, q_periphery, ref_peripheries):
    if q_periphery is None:
        q_periphery = prepare_periphery(q, hw=hw)
    if ref_peripheries is None:
        ref_peripheries = [prepare_periphery(ref, hw=hw) for ref in refs]
    if len(ref_peripheries) != len(refs):
        raise ValueError("provide one periphery cache per reference")
    for prepared, peripheral in zip((q, *refs), (q_periphery, *ref_peripheries), strict=True):
        if (peripheral.centers.shape != (len(prepared.blocks), prepared.blocks.shape[-1])
                or peripheral.centers.device != prepared.blocks.device
                or (hw is not None and tuple(hw) != peripheral.hw)):
            raise ValueError("periphery cache does not match prepared features")
    return q_periphery, ref_peripheries


def _validate(q, refs):
    if not refs:
        raise ValueError("at least one reference is required")
    if any(ref.blocks.shape[-1] != q.blocks.shape[-1] or ref.blocks.device != q.blocks.device
           for ref in refs):
        raise ValueError("query and reference subpatch widths and devices must agree")


def _local_mask(q, refs, hw):
    _, width = _grid(q, hw)
    if any(len(ref.blocks) != len(q.blocks) for ref in refs):
        raise ValueError("Global requires aligned query and reference grids")
    ids = torch.arange(len(q.blocks), device=q.blocks.device)
    row, col = ids // width, ids % width
    return ((row[:, None] - row).abs() > 1) | ((col[:, None] - col).abs() > 1)


def _patch_matches(q, ref, *, far=None, relation=None, weight=None, diagnostics=False):
    """Compare one reference bank with the optional cell-level cost or local stencil."""
    cells = len(q.blocks)
    sim = (q.blocks.flatten(0, 1) @ ref.blocks.flatten(0, 1).T).view(cells, 4, -1, 4)
    if far is not None:
        sim.masked_fill_(far[:, None, :, None], -torch.inf)
    if relation is None or weight == 0:
        if not diagnostics:
            return 1 - sim.amax((2, 3))
        best, nearest = sim.flatten(2).max(-1)
        center = cost = 1 - best
        matched_relation = torch.zeros_like(center)
    else:
        center_cost = 1 - sim
        total_cost = center_cost + weight * relation[:, None, :, None]
        flat = total_cost.flatten(2)
        if not diagnostics:
            return flat.amin(2)
        cost, nearest = flat.min(2)
        center = center_cost.flatten(2).gather(2, nearest[..., None]).squeeze(-1)
        matched_relation = relation.gather(1, nearest // 4)
    return cost, nearest, center, matched_relation


def _control(q, refs, mode, hw, q_periphery, ref_peripheries, weight, diagnostics):
    if mode == "r2_shuffle":
        if not diagnostics:
            return routing.score(q, refs, "r2", weight)
        result = routing.diagnose(q, refs, "r2", weight)
        return Diagnostics(result.scores, result.patch_cost.amax(-1), result.nearest,
                           result.center, result.relation, result.patch_cost, result.empty_pairs)

    exterior = mode in ("r2_periphery_weight", "r2_periphery_joint")
    if mode not in ("global", "average") and not exterior:
        raise ValueError(f"unknown control {mode!r}")
    _validate(q, refs)
    if exterior and (not isfinite(weight) or weight < 0):
        raise ValueError("weight must be nonnegative and finite")
    with torch.autocast(device_type=q.blocks.device.type, enabled=False):
        far = _local_mask(q, refs, hw) if mode == "global" else None
        if exterior:
            q_periphery, ref_peripheries = _peripheries(
                q, refs, hw, q_periphery, ref_peripheries,
            )
        if ref_peripheries is None or not exterior:
            ref_peripheries = [None] * len(refs)

        choices, minimums, peripheral_matches, empty_counts = [], [], [], []
        for ref, peripheral in zip(refs, ref_peripheries, strict=True):
            distance = None
            if exterior:
                distance, empty = _periphery_distance(q_periphery, peripheral)
                if mode == "r2_periphery_weight":
                    if diagnostics:
                        minimum, neighbor = distance.min(1)
                        peripheral_matches.append(neighbor)
                    else:
                        minimum = distance.amin(1)
                    minimums.append(minimum)
                if diagnostics:
                    empty_counts.append(empty.sum())
            joint = distance if mode == "r2_periphery_joint" else None
            choices.append(_patch_matches(q, ref, far=far, relation=joint, weight=weight,
                                          diagnostics=diagnostics))

        if diagnostics:
            patches, nearest, center, relation = map(torch.stack, zip(*choices))
        else:
            patches = torch.stack(choices)
        per_ref = patches.amax(-1)
        ref_weights = periphery_minimum = None
        if mode == "average":
            scores = per_ref.mean(0)
        elif mode == "r2_periphery_weight":
            periphery_minimum = torch.stack(minimums)
            ref_weights = torch.softmax(-periphery_minimum / 0.1, dim=0)
            scores = (ref_weights * per_ref).sum(0)
        else:
            scores = per_ref.amin(0)
        if not diagnostics:
            return scores

        empty_pairs = (torch.stack(empty_counts) if empty_counts
                       else torch.zeros(len(refs), dtype=torch.long, device=scores.device))
        peripheral_nearest = torch.stack(peripheral_matches) if peripheral_matches else None
        return Diagnostics(scores, per_ref, nearest, center, relation, patches, empty_pairs,
                           ref_weights, peripheral_nearest, periphery_minimum)


@torch.no_grad()
def score(q, refs, mode, *, hw=None, q_periphery=None, ref_peripheries=None, weight=0.25):
    """Score a formal control. Pass shuffled reference objects for r2_shuffle."""
    return _control(q, refs, mode, hw, q_periphery, ref_peripheries, weight, False)


@torch.no_grad()
def diagnose(q, refs, mode, *, hw=None, q_periphery=None, ref_peripheries=None, weight=0.25):
    """Report per-reference scores, selected neighbors, and relation-path diagnostics."""
    return _control(q, refs, mode, hw, q_periphery, ref_peripheries, weight, True)


@torch.no_grad()
def compare_wide_r2(q, refs, k, *, weight=0.25):
    """Compare nearest matches, selected cells, and boundaries on identical supports."""
    if q.mask is None:
        raise ValueError("prepare query relations to identify boundary cells")
    wide = routing.diagnose(q, refs, "wide")
    r2 = routing.diagnose(q, refs, "r2", weight)
    wide_selected = routing.select(wide.scores, k)
    r2_selected = routing.select(r2.scores, k)
    intersection = (wide_selected[:, None] == r2_selected[None, :]).any(1).sum()
    boundary = ~q.mask.all(-1)
    return MatchComparison(
        wide, r2, wide.nearest != r2.nearest, wide_selected, r2_selected,
        intersection, intersection / (2 * k - intersection),
        boundary[wide_selected].float().mean(), boundary[r2_selected].float().mean(),
    )


def _r3_match(q, ref, mode, weight, q_periphery, ref_periphery):
    cells = len(q.blocks)
    content = 1 - q.blocks.flatten(0, 1) @ ref.blocks.flatten(0, 1).T
    empty_pairs = torch.zeros((), dtype=torch.long, device=content.device)
    if mode == "wide":
        costs = content
        relation = None
    else:
        relation, empty = routing._relation_distance(q, ref)
        costs = content.view(cells, 4, -1, 4) + weight * relation[:, None, :, None]
        costs = costs.view(cells * 4, -1)
        empty_pairs = empty.sum()

    minimum, nearest_by_patch = costs.min(-1)
    distances, worst_patch = minimum.view(cells, 4).max(-1)
    cell_ids = torch.arange(cells, device=costs.device)
    rows = cell_ids * 4 + worst_patch
    nearest = nearest_by_patch[rows]

    # A separate minimum with the first match masked preserves raster tie order
    # for both neighbors and sorts only the deciding subpatch's candidate costs.
    remaining = costs.index_select(0, rows)
    remaining.scatter_(1, nearest[:, None], torch.inf)
    second_cost, second = remaining.min(-1)
    zero = torch.zeros_like(distances)
    geometry = zero
    peripheral = zero
    if mode == "r2":
        normal_cells = nearest // 4
        geometry = relation[cell_ids, normal_cells]
        exterior, _ = _periphery_distance(q_periphery, ref_periphery)
        peripheral = exterior[cell_ids, normal_cells]

    features = torch.stack((content[rows, nearest], geometry, peripheral,
                            second_cost - distances), dim=-1)
    return distances, features, worst_patch, nearest, second, empty_pairs


@torch.no_grad()
def r3_inputs(q, refs, mode="r2", *, hw=None, q_periphery=None, ref_peripheries=None, weight=0.25):
    """Build the fixed match evidence for the full, ablated, or Wide R3 head."""
    _validate(q, refs)
    if mode not in ("r2", "r2_center", "wide"):
        raise ValueError(f"unknown R3 input mode {mode!r}")
    if not isfinite(weight) or weight < 0:
        raise ValueError("weight must be nonnegative and finite")
    with torch.autocast(device_type=q.blocks.device.type, enabled=False):
        if mode == "r2":
            q_periphery, ref_peripheries = _peripheries(q, refs, hw, q_periphery, ref_peripheries)
        else:
            ref_peripheries = [None] * len(refs)
        results = [_r3_match(q, ref, mode, weight, q_periphery, peripheral)
                   for ref, peripheral in zip(refs, ref_peripheries, strict=True)]
        return R3Inputs(*map(torch.stack, zip(*results)))


class R3Head(nn.Module):
    """Shared 4→16→1 reference weighting with uniform weights at initialization."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(4, 16, dtype=torch.float32),
            nn.GELU(),
            nn.Linear(16, 1, dtype=torch.float32),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, inputs, *, return_weights=False):
        with torch.autocast(device_type=inputs.features.device.type, enabled=False):
            weights = self.network(inputs.features).squeeze(-1).softmax(dim=0)
            scores = (weights * inputs.distances).sum(0)
            return (scores, weights) if return_weights else scores


def pair_loss(scores, positive_mask, temperature=0.1):
    """Image-level mean loss over all positive/negative cell pairs."""
    if (scores.ndim != 1 or positive_mask.shape != scores.shape
            or positive_mask.dtype != torch.bool or positive_mask.device != scores.device):
        raise ValueError("expected matching 1-D scores and Boolean mask on one device")
    if not isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    with torch.autocast(device_type=scores.device.type, enabled=False):
        valid = positive_mask[:, None] & ~positive_mask[None, :]
        scores = scores.float()
        costs = F.softplus((scores[None, :] - scores[:, None]) / temperature)
        return costs.masked_fill_(~valid, 0).sum() / valid.sum().clamp_min(1)

class R4Head(R3Head):
    """Same per-reference network and zero start as R3, with an unconstrained additive score."""
    def forward(self, inputs):
        with torch.autocast(device_type=inputs.features.device.type, enabled=False):
            residuals = self.network(inputs.features).squeeze(-1)
            return inputs.distances.mean(0) + residuals.mean(0)


def closest_feasible(distances, scores, k):
    """An attainable score vector with maximal overlap with the predicted top K. No target mask."""
    if distances.ndim != 2 or distances.shape[0] != 2 or scores.shape != distances.shape[1:]:
        raise ValueError('expected two reference score rows over the same grid')
    selected = routing.select(scores,k)
    member = torch.zeros_like(scores,dtype=torch.bool).scatter_(0,selected,True)
    return torch.where(member, distances.amax(0), distances.amin(0))
