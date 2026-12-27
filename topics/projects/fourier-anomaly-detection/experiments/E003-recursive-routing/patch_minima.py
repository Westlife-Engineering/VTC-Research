"""E003 per-reference raw cosine maxima. Inputs already follow raster cell order."""

from __future__ import annotations

import torch

from bank.router import FEATURE_DIM, MERGER_BLOCK, PATCH_DIM, normalize
from e007.features import LAYER_IMAGE_CHUNK

_CELLS = 576
_PATCHES = 4 * _CELLS
_PATCH_BLOCK = max(LAYER_IMAGE_CHUNK * _PATCHES, 4608)


@torch.inference_mode()
def _search(q, ref, rows, width, block):
    if not isinstance(q, torch.Tensor) or not isinstance(ref, torch.Tensor):
        raise TypeError("expected torch tensors")
    if q.shape != (rows, width) or ref.ndim != 2 or ref.shape[1] != width:
        raise ValueError("wrong query or reference shape")
    if q.dtype != torch.bfloat16 or ref.dtype != torch.bfloat16:
        raise TypeError("expected raw BF16 features")
    if q.device != ref.device or len(ref) == 0 or len(ref) % rows:
        raise ValueError("expected whole reference images on the query device")

    with torch.autocast(device_type=q.device.type, enabled=False):
        query = normalize(q)
        out = query.new_empty((len(ref) // rows, rows))
        for part, raw in enumerate(ref.split(block)):
            # Keep the historical GEMM widths even when they bisect a reference.
            normal = normalize(raw)
            sim = query @ normal.T
            image, offset = divmod(part * block, rows)
            start = 0
            if offset:
                start = min(rows - offset, len(raw))
                prev = out[image]
                torch.maximum(prev, sim[:, :start].amax(1), out=prev)
                image += 1
            count, tail = divmod(len(raw) - start, rows)
            if count:
                end = start + count * rows
                full = sim[:, start:end].view(rows, count, rows)
                out[image:image + count].copy_(full.amax(2).T)
                del full
            if tail:
                out[image + count].copy_(sim[:, -tail:].amax(1))
            del sim, normal
    return out


def merger(q, ref):
    """[576,3584] vs [n*576,3584] raw BF16 -> [n,576] unclamped FP32."""
    return _search(q, ref, _CELLS, FEATURE_DIM, MERGER_BLOCK)


def patches(q, ref):
    """[2304,1280] vs [n*2304,1280] raw BF16 -> [n,2304] unclamped FP32."""
    return _search(q, ref, _PATCHES, PATCH_DIM, _PATCH_BLOCK)


def _check(x):
    if not isinstance(x, torch.Tensor) or x.dtype != torch.float32:
        raise TypeError("expected FP32 maxima")
    if x.ndim != 2 or len(x) == 0 or x.shape[1] not in (_CELLS, _PATCHES):
        raise ValueError("expected [n,576] or [n,2304] maxima")


def _indices(indices, n):
    if isinstance(indices, (list, tuple)) and any(isinstance(i, bool) for i in indices):
        raise TypeError("boolean masks are not image indices")
    ids = torch.as_tensor(indices, device="cpu")
    if ids.ndim != 1 or ids.numel() == 0:
        raise ValueError("expected a nonempty vector of reference indices")
    if ids.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise TypeError("expected integer indices")
    items = ids.tolist()
    if min(items) < 0 or max(items) >= n:
        raise IndexError("reference index out of range")
    if len(set(items)) != len(items):
        raise ValueError("duplicate reference index")
    return ids.long()


@torch.inference_mode()
def pool(x, indices=None):
    """Select whole references by zero-based index, then recover 576 distances."""
    _check(x)
    if indices is not None:
        ids = _indices(indices, len(x))
        x = x.index_select(0, ids.to(x.device))
    distance = 1.0 - x.amax(0).clamp(-1, 1)
    if x.shape[1] == _PATCHES:
        return distance.reshape(_CELLS, 4).amax(1)
    return distance


@torch.inference_mode()
def template(x, index=0):
    """Return 576 template similarities for one reference in a patch search."""
    _check(x)
    if x.shape[1] != _PATCHES:
        raise ValueError("template requires patch maxima")
    i = _indices([index], len(x)).item()
    return x[i].reshape(_CELLS, 4).amax(1).clamp(-1, 1)
