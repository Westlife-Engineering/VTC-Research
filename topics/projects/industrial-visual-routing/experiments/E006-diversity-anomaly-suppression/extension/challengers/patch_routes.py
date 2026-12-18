"""Fixed-budget block-16 patch scores for the E006 challenger comparison."""

from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F


PATCH_ROWS = 2304
FEATURE_WIDTH = 1280
PATCHES_PER_CELL = 4
PATCH_BLOCK = 4608
BUDGET = 192
NEIGHBORS = 5
TAU_SEED = 42
TAU_PATCHES = 512
EPS = 1e-8
F32 = np.float32
ARMS = ("AN16", "AP192", "PA_mean5", "PA_soft5", "PA_image", "PA_patch", "PA_local")


class _Search(NamedTuple):
    anomaly: torch.Tensor
    first_ref_similarity: torch.Tensor
    nearest_ref_similarity: torch.Tensor
    ids: torch.Tensor
    boundary_repairs: int


def _top_nearest_block(distance, k):
    """Smallest FP32 distances, breaking every tie by the original column."""
    width = distance.shape[1]
    # The extra item detects ties straddling the selection boundary. Ordinary
    # tied values inside the returned set need only a sort of the k entries.
    values, ids = torch.topk(distance, min(k + 1, width), dim=1, largest=False, sorted=True)
    repaired_rows = 0
    if width > k:
        cutoff = values[:, k - 1]
        boundary_rows = torch.nonzero(values[:, k] == cutoff, as_tuple=True)[0]
        repaired_rows = boundary_rows.numel()
        if repaired_rows:
            matching = distance.index_select(0, boundary_rows) == cutoff[boundary_rows, None]
            columns = torch.arange(width, device=distance.device, dtype=torch.int32)
            equal_columns = torch.where(matching, columns, width)
            first_equal = torch.topk(equal_columns, k, dim=1, largest=False, sorted=True).values.long()
            first_k_values = values[boundary_rows, :k]
            strict = (first_k_values < cutoff[boundary_rows, None]).sum(dim=1, keepdim=True)
            equal_rank = torch.arange(k, device=distance.device) - strict
            replacements = first_equal.gather(1, equal_rank.clamp_min(0))
            ids[boundary_rows, :k] = torch.where(equal_rank >= 0, replacements, ids[boundary_rows, :k])

    values, ids = values[:, :k], ids[:, :k]
    by_index = torch.argsort(ids, dim=1, stable=True)
    sorted_values = values.gather(1, by_index)
    sorted_ids = ids.gather(1, by_index)
    by_value = torch.argsort(sorted_values, dim=1, stable=True)
    return sorted_values.gather(1, by_value), sorted_ids.gather(1, by_value), repaired_rows


def _nearest_reference(unit, bank):
    images = bank.unflatten(0, (len(bank) // PATCH_ROWS, PATCH_ROWS))
    centers = F.normalize(images.mean(dim=1), dim=1, eps=EPS)
    query_center = F.normalize(unit.mean(dim=0), dim=0, eps=EPS)
    similarities = centers @ query_center
    nearest = int(similarities.argmax().item())
    return nearest, similarities[nearest]


def _search(unit, bank, nearest_image):
    best = unit.new_full((len(unit),), -torch.inf)
    values = indices = first = nearest = None
    repairs = 0
    nearest_start = nearest_image * PATCH_ROWS
    for offset, block in enumerate(bank.split(PATCH_BLOCK)):
        start = offset * PATCH_BLOCK
        sim = unit @ block.T  # Preserve the original full query and reference GEMM dimensions.
        best = torch.maximum(best, sim.amax(dim=1))
        if start == 0:
            first = sim[:, :PATCH_ROWS].amax(dim=1).clamp(-1, 1)
        if start <= nearest_start < start + len(block):
            left = nearest_start - start
            nearest = first if nearest_image == 0 else sim[:, left:left + PATCH_ROWS].amax(dim=1).clamp(-1, 1)
        # Reuse the FP32 Gram storage. add_ after neg_ gives 1 - clamp(sim).
        distance = sim.clamp_(-1, 1).neg_().add_(1)
        block_values, block_ids, block_repairs = _top_nearest_block(distance, NEIGHBORS)
        repairs += block_repairs
        block_ids.add_(start)
        del distance, sim
        if indices is None:
            values, indices = block_values, block_ids
        else:
            candidates = torch.cat((values, block_values), dim=1)
            # Earlier blocks have smaller raster indices within every tied distance.
            keep = torch.argsort(candidates, dim=1, stable=True)[:, :NEIGHBORS]
            values = candidates.gather(1, keep)
            indices = torch.cat((indices, block_ids), dim=1).gather(1, keep)
    anomaly = 1.0 - best.clamp(-1, 1)
    if first is None or nearest is None or not torch.equal(anomaly, values[:, 0]):
        raise ValueError("non-finite or inconsistent block-16 nearest-neighbor search")
    return _Search(anomaly, first, nearest, indices, repairs)


def _temperature(squared_distance):
    # Freeze the sampling positions without consuming the caller's RNG state.
    rng = torch.Generator(device="cpu").manual_seed(TAU_SEED)
    count = min(TAU_PATCHES, len(squared_distance))
    sample = torch.randperm(len(squared_distance), generator=rng, device="cpu")[:count]
    median = squared_distance.index_select(0, sample.to(squared_distance.device)).median()
    return median.clamp_min(EPS), median < EPS


def _residuals(unit, bank, indices):
    neighbors = bank.index_select(0, indices.flatten()).reshape(len(unit), NEIGHBORS, unit.shape[1])
    mean = neighbors.mean(dim=1)
    mean_residual = torch.linalg.vector_norm(unit - mean, dim=1)
    # Compute true squared L2 on the five retrieved vectors. This remains defined
    # on zero rows, for which 2 * cosine distance is not their squared L2.
    squared = (neighbors - unit[:, None, :]).square_().sum(dim=-1)
    tau, floored = _temperature(squared)
    weights = torch.softmax(-squared / tau, dim=1)
    soft = (weights[:, :, None] * neighbors).sum(dim=1)
    soft_residual = torch.linalg.vector_norm(unit - soft, dim=1)
    return mean_residual, soft_residual, tau, floored


def _probability_weight(similarity):
    return F32(0.5) + F32(0.5) * similarity


@torch.inference_mode()
def select(q, bank):
    """Return 192 original cell IDs and 576 FP32 selection scores for each arm.

    q contains the restored block-16 BF16 rows in groups of four patches per
    merger cell. bank contains one or more complete FP32 unit reference images
    in frozen library order. Inputs reside on the same CPU or CUDA device.
    """
    if (not isinstance(q, torch.Tensor) or q.shape != (PATCH_ROWS, FEATURE_WIDTH)
            or q.dtype != torch.bfloat16 or q.device.type not in ("cpu", "cuda")):
        raise ValueError(f"q must be BF16 [{PATCH_ROWS},{FEATURE_WIDTH}] on CPU or CUDA")
    if (not isinstance(bank, torch.Tensor) or bank.ndim != 2 or bank.shape[1] != FEATURE_WIDTH
            or not len(bank) or len(bank) % PATCH_ROWS or bank.dtype != torch.float32 or bank.device != q.device):
        raise ValueError("bank must hold complete unit FP32 reference images on the query device")
    if (torch.get_float32_matmul_precision() != "highest"
            or (q.device.type == "cuda" and torch.backends.cuda.matmul.allow_tf32)):
        raise ValueError("block-16 search requires full FP32 matmul precision with TF32 disabled")
    with torch.autocast(device_type=q.device.type, enabled=False):
        unit = F.normalize(q.float(), dim=-1, eps=EPS)
        reference, reference_score = _nearest_reference(unit, bank)
        hits = _search(unit, bank, reference)
        mean, soft, tau, floored = _residuals(unit, bank, hits.ids)
        patch_maps = torch.stack((hits.anomaly, hits.first_ref_similarity, hits.nearest_ref_similarity, mean, soft))
        replay_stats = torch.stack((reference_score, tau, floored.float())).cpu().numpy()
        patch_maps = patch_maps.cpu().numpy().reshape(5, -1, PATCHES_PER_CELL)
    if not np.isfinite(patch_maps).all() or not np.isfinite(replay_stats).all():
        raise ValueError("non-finite block-16 patch scores")

    anomaly, first_r, nearest_r, mean, soft = patch_maps
    a16 = anomaly.max(axis=1)
    first_weight = _probability_weight(first_r.max(axis=1))
    maps = {
        "AN16": a16,
        "AP192": a16 * first_weight,
        "PA_mean5": mean.max(axis=1) * first_weight,
        "PA_soft5": soft.max(axis=1) * first_weight,
        "PA_image": a16 * _probability_weight(nearest_r.max(axis=1)),
        "PA_patch": (anomaly * _probability_weight(first_r)).max(axis=1),
        "PA_local": (anomaly * _probability_weight(nearest_r)).max(axis=1),
    }
    orders = {
        arm: np.argsort(-raw, kind="stable")[:BUDGET].astype(np.int64, copy=False)
        for arm, raw in maps.items()
    }
    trace = {
        "bank_images": len(bank) // PATCH_ROWS,
        "nearest_image_index": reference,
        "nearest_image_center_cosine": float(replay_stats[0]),
        "soft_tau_squared_l2": float(replay_stats[1]),
        "soft_tau_floored": bool(replay_stats[2]),
        "top5_boundary_repairs": hits.boundary_repairs,
    }
    return orders, maps, trace
