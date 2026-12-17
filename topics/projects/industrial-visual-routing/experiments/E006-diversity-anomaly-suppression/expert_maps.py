"""Transfer raw expert patch scores to the Qwen 24 × 24 spatial grid."""
from functools import lru_cache

import numpy as np


QWEN_SIDE = 24
KEEP = 192


@lru_cache(maxsize=16)
def overlap(source, target):
    """Integer intersection lengths on the common source × target grid."""
    source_start = np.arange(source) * target
    target_start = np.arange(target) * source
    left = np.maximum(target_start[:, None], source_start[None, :])
    right = np.minimum(target_start[:, None] + source, source_start[None, :] + target)
    weights = np.maximum(0, right - left)
    if not np.all(weights.sum(axis=1) == source):
        raise ValueError("Target intervals lost source coverage")
    return weights


def area_map(raw, target=QWEN_SIDE):
    if raw.ndim != 2 or min(raw.shape) == 0 or not np.isfinite(raw).all():
        raise ValueError("Expected a finite rectangular source map")
    height, width = raw.shape
    return (overlap(height, target) @ raw.astype(np.float64) @ overlap(width, target).T) / (height * width)


def descending_order(heatmap):
    if heatmap.shape != (QWEN_SIDE, QWEN_SIDE) or not np.isfinite(heatmap).all():
        raise ValueError("Expected a finite 24 × 24 heatmap")
    flat = heatmap.ravel()
    return np.lexsort((np.arange(flat.size), -flat))[:KEEP].astype(np.int32)


def selection_maps(dino, patchcore):
    if dino.shape != (48, 48) or not np.isfinite(dino).all():
        raise ValueError("Expected a finite 48 × 48 DINO distance map")
    if patchcore.ndim != 3 or patchcore.shape[-1] != 5 or not np.isfinite(patchcore).all():
        raise ValueError("Expected five finite PatchCore distances per patch")
    if (patchcore[:, :, 1:] < patchcore[:, :, :-1]).any():
        raise ValueError("PatchCore neighbor distances are out of order")
    maps = {
        "dino192": dino.reshape(QWEN_SIDE, 2, QWEN_SIDE, 2).max(axis=(1, 3)),
        "pc_map_1": area_map(patchcore[:, :, 0]),
        "pc_map_5": area_map(patchcore.mean(axis=-1, dtype=np.float64)),
    }
    return {
        key: value
        for arm, heatmap in maps.items()
        for key, value in (
            (f"{arm}_heatmap", heatmap),
            (f"{arm}_order", descending_order(heatmap)),
        )
    }


def mean_top_one_percent(raw):
    """Promote to float64 before the mean, matching the upstream float buffer."""
    flat = raw.astype(np.float64).ravel()
    count = max(1, flat.size // 100)
    return float(np.sort(flat)[-count:][::-1].mean())
