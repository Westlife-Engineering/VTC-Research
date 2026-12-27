"""R114. Offline, mask-conditioned, fixed-layout input interventions only."""
from __future__ import annotations

import base64
import math

import numpy as np
import torch

import swap_matched


N = 576
PATCH = (4*N, 3*2*14*14)
MERGER = (N, 3584)
CODES = ("00", "01", "10", "11")  # R bit first, then M
MODES = ("local", "far", "both", "common")


def _cells(values, *, layout=False):
    if layout and isinstance(values, (set, frozenset, dict)):
        raise ValueError("a layout needs a raster order")
    ids = list(values)
    if not ids or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
                      or not 0 <= i < N for i in ids):
        raise ValueError("expected nonempty original raster cell IDs")
    ids = list(map(int, ids))
    if len(set(ids)) != len(ids) or (layout and (len(ids) != 192 or ids != sorted(ids))):
        raise ValueError("invalid layout or duplicate cell")
    return sorted(ids)


def _bf16(x, shape):
    if (not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16 or x.shape != shape
            or x.layout != torch.strided or not x.is_contiguous()):
        raise ValueError(f"expected contiguous BF16 {shape}")


def cost(q, d):
    """One FP64 energy per group of four actual BF16 patch_embed input rows."""
    for x in (q, d):
        _bf16(x, PATCH)
    a, b = (x.detach().cpu().float().numpy().reshape(N, -1) for x in (q, d))
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("nonfinite input")
    delta = np.subtract(a, b, dtype=np.float64, order="C")
    np.square(delta, out=delta)
    return delta.sum(axis=1, dtype=np.float64)


def choose_cost(cost, R, M, target):
    """One common intervention for R, M and F. Never take a partial match."""
    r, m = (set(_cells(s, layout=True)) for s in (R, M))
    treated = _cells(target)
    d2 = np.asarray(cost)
    groups = {code: [] for code in CODES}
    for i in range(N):
        groups[f"{int(i in r)}{int(i in m)}"].append(i)
    parts = [swap_matched.choose_cost(d2, groups[code], treated) for code in CODES]
    strata = [dict(code=code, **{k: item[k] for k in ("allowed_n", "hit_n", "pool_n", "status")})
              for code, item in zip(CODES, parts, strict=True)]
    assert sum(x["allowed_n"] for x in parts) == N
    assert sorted(i for x in parts for i in x["treated"]) == treated
    result = dict(status="insufficient_controls", strata=strata, treated=treated, control=[], pairs=[],
                  treated_sq=math.fsum(d2[i] for i in treated), control_sq=None,
                  mismatch_sq=None, max_gap=None)
    if any(x["status"] == "insufficient_controls" for x in parts):
        return result
    pairs = [p for part in parts for p in part["pairs"]]
    control = sorted(j for i, j in pairs)
    assert sorted(i for i, j in pairs) == treated and len(set(control)) == len(treated)
    assert not set(control).intersection(treated)
    assert all((i in r, i in m) == (j in r, j in m) for i, j in pairs)
    matched = [x for x in parts if x["status"] == "ok"]
    result.update(status="ok", pairs=pairs, control=control,
                  control_sq=math.fsum(d2[i] for i in control),
                  mismatch_sq=math.fsum(x["mismatch_sq"] for x in matched),
                  max_gap=max(x["max_gap"] for x in matched))
    return result


def replace_pixels(q, d, cells):
    """Make a fresh patch tensor in original raster order, before ViT windowing."""
    for x in (q, d):
        _bf16(x, PATCH)
    if q.device != d.device:
        raise ValueError("different devices")
    ids = torch.tensor(_cells(cells), device=q.device, dtype=torch.long)
    indices = (4*ids[:, None]+torch.arange(4, device=q.device)).flatten()
    updated = q.clone()
    updated.index_copy_(0, indices, d.index_select(0, indices))
    # Verify entire groups independently of the flattened index expression.
    use = torch.zeros(N, device=q.device, dtype=torch.bool)
    use[ids] = True
    expected = torch.where(use[:, None], d.view(N, -1), q.view(N, -1))
    assert torch.equal(updated.view(N, -1).view(torch.uint8), expected.view(torch.uint8))
    return updated


def replace_rgb(q, d, cells):
    """Audit only. Splice the resized RGB images independently of tensor packing."""
    for x in (q, d):
        if not isinstance(x, np.ndarray) or x.shape != (672, 672, 3) or x.dtype != np.uint8:
            raise ValueError("expected a 672-square uint8 RGB view")
    out = q.copy()
    for cell in _cells(cells):
        y, x = divmod(cell, 24)
        sl = np.s_[28*y:28*(y+1), 28*x:28*(x+1)]
        out[sl] = d[sl]
    return out


def split_merger(q, z, cells, partner):
    """'far' pins this side's cells. 'common' pins both sides' cells to q."""
    for x in (q, z):
        _bf16(x, MERGER)
    if q.device != z.device:
        raise ValueError("different devices")
    active, other = _cells(cells), _cells(partner)
    if len(active) != len(other) or not set(active).isdisjoint(other):
        raise ValueError("expected equal, disjoint intervention sets")
    ids = torch.tensor(active, device=q.device, dtype=torch.long)
    local, far = q.clone(), z.clone()
    local.index_copy_(0, ids, z.index_select(0, ids))
    far.index_copy_(0, ids, q.index_select(0, ids))
    mask = torch.zeros((N, 1), device=q.device, dtype=torch.bool)
    mask[ids] = True
    for truth, got in ((z, torch.where(mask, local, far)), (q, torch.where(mask, far, local))):
        assert torch.equal(truth.view(torch.uint8), got.view(torch.uint8))
    # Use the identical subset of output positions on both sides, even
    # though the two towers saw different splices in their input tensors.
    mask[other] = True
    common = torch.where(mask, q, z)
    check = z.clone()
    union = sorted(active + other)
    check[union] = q[union]
    assert torch.equal(common.view(torch.uint8), check.view(torch.uint8))
    return dict(local=local, far=far, both=z, common=common)


def local_bytes(z, cells):
    """Native contiguous BF16 bytes in ascending original cell order."""
    _bf16(z, MERGER)
    ids = torch.tensor(_cells(cells), device=z.device, dtype=torch.long)
    subset = z.index_select(0, ids).detach().cpu().contiguous()
    return subset.view(torch.uint8).numpy().tobytes()


def decode_local(payload, cells):
    """CPU verifier helper. Caller checks local_sha and the original RGB receipt."""
    raw = base64.b64decode(payload, validate=True)
    n = len(_cells(cells))
    if len(raw) != n*MERGER[1]*2:
        raise ValueError("wrong BF16 row payload length")
    return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).view(n, MERGER[1])
