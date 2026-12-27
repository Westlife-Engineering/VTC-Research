"""R24. Per-patch spatial controls for one original-order intermediate layer."""
import operator

import torch
from torch.nn import functional as F


MODES = ("aligned_nn", "shift_nn", "aligned_mean", "shift_mean")


def _tensor(x, ndim):
    if (not isinstance(x, torch.Tensor) or x.layout != torch.strided
            or x.device.type not in ("cpu", "cuda") or x.dtype != torch.bfloat16
            or x.ndim != ndim or min(x.shape) <= 0):
        raise ValueError("expected a nonempty strided CPU or CUDA BF16 tensor")
    if x.is_cuda and torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("disable TF32 before using spatial references")


def _bank(raw):
    _tensor(raw, 3)
    if raw.shape[1] % 8:
        raise ValueError("half-grid rotation requires an even number of four-row cells")
    return raw.shape


def _check(query, shape, device, omit):
    _tensor(query, 2)
    n, rows, width = shape
    if query.shape != (rows, width) or query.device != device or not torch.isfinite(query).all():
        raise ValueError("invalid query device, shape or values")
    if omit is None:
        return None
    if isinstance(omit, (bool, torch.Tensor)):
        raise ValueError("expected a reference image number")
    try:
        index = operator.index(omit)
    except TypeError as exc:
        raise ValueError("expected a reference image number") from exc
    if n < 2 or not 0 <= index < n:
        raise ValueError("invalid whole-image exclusion")
    return index


class Reference:
    """Persistent FP32 storage is (n+1) * 4m * d elements. No retained BF16 input."""

    @torch.no_grad()
    def __init__(self, raw):
        self.shape = _bank(raw)
        n, rows, width = self.shape
        # Batch over positions. Never materialize all image/position pairs.
        self._unit = torch.empty((rows, n, width), dtype=torch.float32, device=raw.device)
        with torch.autocast(device_type=raw.device.type, enabled=False):
            finite = []
            for i, image in enumerate(raw):
                finite.append(torch.isfinite(image).all())
                self._unit[:, i].copy_(F.normalize(image.float(), dim=-1, eps=1e-8))
            if not torch.stack(finite).all():
                raise ValueError("nonfinite reference")
            self._mean = self._unit.mean(dim=1)

    def _parts(self, omit):
        if omit is None:
            return (self._unit,), self._mean
        # Both searches and averages skip the same entire image, including shifted rows.
        parts = tuple(x for x in (self._unit[:, :omit], self._unit[:, omit+1:]) if x.size(1))
        mean = parts[0].sum(dim=1)
        if len(parts) == 2:
            mean.add_(parts[1].sum(dim=1))
        return parts, mean.div_(self.shape[0] - 1)

    @torch.no_grad()
    def maps(self, query, omit=None):
        """Return FP32 [4,m] in MODES order, on the query device."""
        omit = _check(query, self.shape, self._unit.device, omit)
        with torch.autocast(device_type=query.device.type, enabled=False):
            parts, mean = self._parts(omit)
            q = F.normalize(query.float(), dim=-1, eps=1e-8)
            half = len(q)//2
            pair = torch.stack((q, q.roll(half, dims=0)), dim=2)
            best = torch.bmm(parts[0], pair).amax(dim=1)
            if len(parts) == 2:
                best = torch.maximum(best, torch.bmm(parts[1], pair).amax(dim=1))
            avg = torch.bmm(mean.unsqueeze(1), pair).squeeze(1)
            # Second column was computed in reference order. A half turn is self-inverse.
            sim = torch.stack((best[:,0], best[:,1].roll(half),
                               avg[:,0], avg[:,1].roll(half)))
            distance = 1.0 - sim.clamp_(-1, 1)
            return distance.reshape(4, -1, 4).amax(dim=2)


@torch.no_grad()
def direct(query, raw, omit=None):
    """Small audits only. Shift each reference and average the scalar dot products."""
    shape = _bank(raw)
    omit = _check(query, shape, raw.device, omit)
    n, rows, width = shape
    cells = rows // 4
    with torch.autocast(device_type=query.device.type, enabled=False):
        q = F.normalize(query.float(), dim=-1, eps=1e-8).reshape(cells, 4, width)
        best = torch.full((2, cells, 4), -torch.inf, device=q.device, dtype=torch.float32)
        totals = torch.zeros_like(best)
        for i, image in enumerate(raw):
            if not torch.isfinite(image).all():
                raise ValueError("nonfinite reference")
            if i == omit:
                continue
            x = F.normalize(image.float(), dim=-1, eps=1e-8).reshape(cells, 4, width)
            for j, shift in enumerate((0, cells//2)):
                other = x if not shift else x.roll(-shift, dims=0)
                sim = (q * other).sum(dim=-1)
                best[j] = torch.maximum(best[j], sim)
                totals[j].add_(sim)
        scores = torch.cat((best, totals / (n - int(omit is not None))), dim=0)
        return (1.0 - scores.clamp(-1, 1)).max(dim=2).values
