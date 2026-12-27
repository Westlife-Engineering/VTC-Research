"""R22. Select one unchanged raw reference patch in each four-row merger cell."""
from math import isqrt

import torch
from torch.nn import functional as F


METHODS = ("cycle", "typical", "extreme")


def _choose(image, cells, method):
    # Same FP32 last-axis convention as e007.features.normalize (common.EPS).
    x = F.normalize(image.view(cells, 4, -1).float(), dim=-1, eps=1e-8)
    cosine = torch.bmm(x, x.transpose(1, 2)).clamp_(-1, 1)
    cosine.diagonal(dim1=1, dim2=2).zero_()
    scores = cosine.sum(dim=2)
    # Both reductions return the first local row in an exact FP32 tie.
    return scores.argmax(dim=1) if method == "typical" else scores.argmin(dim=1)


@torch.no_grad()
def compact(raw, method):
    """CPU BF16 [n, 4*m, d] -> raw BF16 [n, m, d], int64 local indices [n, m].

    Pass all images in their original order. Only cycle requires a square cell grid.
    """
    if not isinstance(method, str) or method not in METHODS:
        raise ValueError("unknown row selection method")
    if (not isinstance(raw, torch.Tensor) or raw.device.type != "cpu" or raw.layout != torch.strided
            or raw.dtype != torch.bfloat16 or raw.ndim != 3 or not raw.is_contiguous()
            or min(raw.shape) < 1 or raw.shape[1] % 4):
        raise ValueError("expected contiguous CPU BF16 [n,4*m,d] with positive dimensions")

    n, rows, width = raw.shape
    cells = rows // 4
    side = isqrt(cells)
    if method == "cycle" and side * side != cells:
        raise ValueError("cycle requires a square merger grid")
    pos = torch.arange(cells, dtype=torch.int64, device="cpu")
    if method == "cycle":
        phase = pos // side + pos % side
    offsets = pos * 4
    output = raw.new_empty((n, cells, width))
    local = pos.new_empty((n, cells))
    with torch.autocast(device_type="cpu", enabled=False):
        for i, image in enumerate(raw):
            if not torch.isfinite(image).all():
                raise ValueError("nonfinite reference row")
            if method == "cycle":
                local[i] = (phase + i) % 4
            else:
                local[i] = _choose(image, cells, method)
            # Gather from BF16, never from the normalized scores or a pooled patch.
            torch.index_select(image, 0, offsets + local[i], out=output[i])
    return output, local
