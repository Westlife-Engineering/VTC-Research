"""R36. One common center per query or product, fixed c18 gate and LF/J actions."""
from __future__ import annotations

import math

import numpy as np
import torch

from frontend import FULL_GRID, native, unit_rows
from bank.router import EPS
import joint
import live_cuts as lc
from route_arms import row_signature
from runio import sha_tensor


ARMS = ["r36_image", "r36_product", "r36_offset"]
CHECK = "r36_identity"
PARENT = "c18_p_j"
LOW = lc.bg.old.LOW_FIXED


def needs(arm):
    if arm not in [CHECK, *ARMS]:
        raise KeyError(arm)
    return lc.needs(PARENT)


def _mean(unit):
    assert unit.ndim == 2 and unit.dtype == torch.float32 and min(unit.shape) > 0
    center = unit.mean(dim=0, dtype=torch.float64).float()
    assert torch.isfinite(center).all()
    return center


def support_centers(raw):
    """Canonical product and half-channel-shifted means of raw host BF16 rows."""
    assert raw.device.type == "cpu" and raw.ndim == 2 and raw.dtype == torch.bfloat16
    assert raw.size(1) % 2 == 0
    center = _mean(unit_rows(raw))
    return center, center.roll(center.numel() // 2)


def direction(q, center):
    """Broadcast a single vector across the query; fallback follows R27."""
    assert q.ndim == 2 and center.shape == (q.size(1),) and q.device == center.device
    assert q.dtype == center.dtype == torch.float32
    delta = q - center
    norm = torch.linalg.vector_norm(delta, dim=1, keepdim=True)
    mask = norm < EPS
    unit = torch.where(mask, q, delta / norm.clamp_min(EPS))
    matrix = (unit @ unit.T).cpu().numpy()
    assert np.isfinite(matrix).all()
    return matrix, int(mask.sum().item())


def verify_support(raw, centers, device_units):
    """Audit the CPU source against independent FP64 rows and the query-device bank."""
    product, offset = centers
    assert device_units.shape == raw.shape
    total = np.zeros(raw.size(1), np.float64)
    for block in raw.split(576):
        x = block.float().numpy().astype(np.float64)
        x /= np.maximum(EPS, np.linalg.norm(x, axis=1, keepdims=True))
        total += x.sum(axis=0)
    for other in (total / len(raw), _mean(device_units).cpu().numpy()):
        np.testing.assert_allclose(product.numpy(), other, rtol=1.e-5, atol=2.e-6)
    left, right = product.chunk(2)
    assert torch.equal(offset, torch.cat((right, left)))
    again = support_centers(raw)
    assert all(sha_tensor(a) == sha_tensor(b) for a, b in zip(centers, again, strict=True))


def verify(q, center, matrix, fallback):
    """CPU FP64 witness using the actual FP32 inputs. Never select on this witness."""
    x = q.detach().cpu().numpy().astype(np.float64)
    c = center.detach().cpu().numpy().astype(np.float64)
    assert x.ndim == 2 and c.shape == (x.shape[1],)
    assert matrix.shape == (len(x), len(x)) and matrix.dtype == np.float32
    delta = x - c
    norms = np.sqrt(np.einsum("ij,ij->i", delta, delta))
    mask = (torch.linalg.vector_norm(q - center, dim=1, keepdim=True) < EPS).flatten().cpu().numpy()
    assert fallback == int(mask.sum())
    # A norm close enough to round to the other side of EPS follows the live mask.
    assert np.all((mask == (norms < EPS)) | np.isclose(norms, EPS, rtol=2.e-5, atol=0.))
    expected = delta.copy()
    expected[~mask] /= norms[~mask, None]
    expected[mask] = x[mask]
    np.testing.assert_allclose(matrix, expected @ expected.T, atol=2.e-5, rtol=0.)
    return True


def _center(f, arm, check):
    q = f.query
    if arm == "r36_image":
        center = _mean(q)
        if check:
            expected = q.cpu().numpy().mean(axis=0, dtype=np.float64)
            np.testing.assert_allclose(center.cpu().numpy(), expected, rtol=1.e-5, atol=2.e-6)
            assert sha_tensor(center) == sha_tensor(_mean(q))
        return center, len(q)
    bank = f.bank
    raw = bank.raw["merger"]
    assert raw.shape == (bank.n * 576, q.size(1))
    if not hasattr(bank, "_centers36"):
        bank._centers36 = support_centers(raw)
    if check and not getattr(bank, "_verified36", False):
        verify_support(raw, bank._centers36, f.normal)
        bank._verified36 = True
    center = bank._centers36[0 if arm == "r36_product" else 1]
    return center.to(q.device), len(raw)


def _common(f, k, check):
    maps, gram = f.maps, f.gram
    fit, _ = lc._fit(f.bank, lc.NO_MEAN)
    branch, action, signals = lc.classify(PARENT, maps, fit, k)
    info = dict(gate_arm=lc.NO_MEAN, signals=signals, branch=branch, action=action, steps=k,
                x=None, maps_sha=row_signature(maps), merger_sha=row_signature(maps[0]),
                gram_sha=row_signature(gram))
    state = dict(info=info, check=check)
    if branch == "H":
        assert action == lc.JOINT
        state["high"] = joint.select(maps[0], gram, k, "joint")[0]
    else:
        assert branch == "L" and action == LOW
    return state


def _lf(f, k, matrix):
    order, info = native.select(LOW, FULL_GRID, k, f.gram, f.maps[0], matrix, trace=False)
    assert info["action"] == LOW and info["steps"] == k
    return order


@torch.no_grad()
def pick(f, arm, k=192):
    needs(arm)
    assert k == 192
    if not hasattr(f, "_r36"):
        f._r36 = _common(f, k, arm == CHECK)
    state = f._r36
    assert arm != CHECK or state["check"], "identity must run first"
    info = dict(state["info"])
    if "high" in state:
        return state["high"], info
    if arm == CHECK:
        matrix = f.residual
        return _lf(f, k, matrix), dict(info, residual_sha=row_signature(matrix))

    center, count = _center(f, arm, state["check"])
    matrix, fallback = direction(f.query, center)
    order = _lf(f, k, matrix)
    if state["check"]:
        verify(f.query, center, matrix, fallback)
        repeated, hits = direction(f.query, center)
        assert hits == fallback and row_signature(matrix) == row_signature(repeated)
        assert np.array_equal(order, _lf(f, k, repeated))
    vector = center.cpu()
    norm = math.sqrt(math.fsum(np.square(vector.numpy().astype(np.float64))))
    return order, dict(info, source=arm, center_sha=sha_tensor(vector), center_norm=norm,
                       center_rows=count, residual_sha=row_signature(matrix), fallback=fallback)


def audit(root, frozen):
    from centered_verify import audit as check
    return check(root, frozen)
