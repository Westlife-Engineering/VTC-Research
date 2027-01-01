"""E003 R5 cross-calibration and Wide-stratified selection controls."""

import hashlib
import json
from typing import NamedTuple

import torch

import routing


_SEGMENT_SIZE = 16
_MODES = ("r5", "r5_shuffle", "r5_rank")


class Details(NamedTuple):
    wide: torch.Tensor
    penalty: torch.Tensor
    corrected: torch.Tensor


class Controls(NamedTuple):
    shuffle: torch.Tensor
    rank: torch.Tensor


def _check_cells(cells):
    if cells == 0 or cells % _SEGMENT_SIZE:
        raise ValueError("expected a positive multiple of 16 query cells")


def _check_k(k, cells):
    if type(k) is not int or not 1 <= k <= cells:
        raise ValueError("expected 1 <= k <= number of cells")


def _support_ids(ids):
    if isinstance(ids, str) or len(ids) != 2 or any(
        not isinstance(identifier, str) or not identifier for identifier in ids
    ):
        raise ValueError("expected two nonempty support identifiers")
    return tuple(sorted(ids))


@torch.no_grad()
def details(q, refs):
    """Return the Wide score, matched normal distance, and their signed difference."""
    _check_cells(len(q.blocks))
    if len(refs) != 2:
        raise ValueError("R5 requires exactly two references")
    if any(blocks.ndim != 3 or blocks.shape[1] != 4 or min(blocks.shape) < 1
           or blocks.dtype != torch.float32 for blocks in (q.blocks, *(r.blocks for r in refs))):
        raise ValueError("expected nonempty prepared FP32 subpatches [cells,4,width]")

    wide = routing.diagnose(q, refs, "wide")
    ref_cost, worst = wide.patch_cost.max(dim=-1)
    matched = wide.nearest.gather(-1, worst.unsqueeze(-1)).squeeze(-1)

    a, b = (ref.blocks.flatten(0, 1) for ref in refs)
    with torch.autocast(device_type=a.device.type, enabled=False):
        similarity = a @ b.T
        a_penalty = 1 - similarity.amax(dim=1)[matched[0]]
        b_penalty = 1 - similarity.amax(dim=0)[matched[1]]

    penalty = torch.where(
        ref_cost[0] == ref_cost[1],
        (a_penalty + b_penalty) / 2,
        torch.where(ref_cost[0] < ref_cost[1], a_penalty, b_penalty),
    )
    return Details(wide.scores, penalty, wide.scores - penalty)


def _shuffle_offsets(ids, segment_count):
    """Derive one independent nonzero circular offset per Wide-rank segment."""
    offsets = []
    for segment in range(segment_count):
        key = json.dumps(["e003-r5-shuffle", *ids, segment], separators=(",", ":"))
        digest = hashlib.sha256(key.encode("utf-8")).digest()
        generator = torch.Generator(device="cpu").manual_seed(int.from_bytes(digest[:8], "big"))
        shifts = torch.randint(1, _SEGMENT_SIZE, (), generator=generator, device="cpu")
        offsets.append(shifts.item())
    return offsets


@torch.no_grad()
def controls(wide, penalty, ids, k):
    """Produce binary scores whose top k recover the segment-matched control masks."""
    if wide.ndim != 1 or wide.shape != penalty.shape or wide.device != penalty.device:
        raise ValueError("expected matching one-dimensional scores on the same device")
    _check_cells(len(wide))
    _check_k(k, len(wide))
    ids = _support_ids(ids)
    wide, penalty = wide.float(), penalty.float()

    segments = wide.argsort(descending=True, stable=True).view(-1, _SEGMENT_SIZE)
    selected = torch.zeros_like(wide, dtype=torch.bool)
    selected[routing.select(wide - penalty, k)] = True
    counts = selected[segments].sum(dim=1, keepdim=True)
    slots = torch.arange(_SEGMENT_SIZE, device=wide.device)
    chosen = (slots < counts).flatten().float()
    rank = torch.zeros_like(wide).scatter_(0, segments.flatten(), chosen)

    shifts = torch.tensor(_shuffle_offsets(ids, len(segments)), device=wide.device)
    sources = (slots - shifts.unsqueeze(-1)) % _SEGMENT_SIZE
    shuffled_scores = wide[segments] - penalty[segments].gather(1, sources)
    # Start in raster order so ties use the global cell index within each segment.
    raster = segments.argsort(dim=1)
    shuffled_order = shuffled_scores.gather(1, raster).argsort(
        dim=1, descending=True, stable=True,
    )
    shuffled_cells = segments.gather(1, raster.gather(1, shuffled_order))
    shuffle = torch.zeros_like(wide).scatter_(0, shuffled_cells.flatten(), chosen)
    return Controls(shuffle, rank)


@torch.no_grad()
def score(q, refs, ids, mode, k):
    """Return FP32 scores for R5 or its selection controls in raster order."""
    if mode not in _MODES:
        raise ValueError(f"unknown R5 mode {mode!r}")
    if mode == "r5":
        _support_ids(ids)
        _check_k(k, len(q.blocks))
        return details(q, refs).corrected

    calibrated = details(q, refs)
    control = controls(calibrated.wide, calibrated.penalty, ids, k)
    return control.shuffle if mode == "r5_shuffle" else control.rank
