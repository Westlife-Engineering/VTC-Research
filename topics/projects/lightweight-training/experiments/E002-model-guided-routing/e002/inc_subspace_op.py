"""B8. Remove the variation represented by the 16 pooled support rows.

With Q spanning the centered rows and P=QQ', the unscaled candidate is
mu + (I-P)(x-mu). It preserves the component outside that span and resets
the component inside to P mu. These directions can include missing parts
and position cues. The final per-row scale restoration changes both components.
All inputs are actual CPU BF16 rows. Geometry uses FP64 up to one BF16 cast.
"""
from __future__ import annotations

from itertools import combinations

import torch

_EPS = torch.finfo(torch.float64).eps


def _input(rows, n):
    if (rows.device.type != "cpu" or rows.dtype != torch.bfloat16 or rows.ndim != 2
            or len(rows) != n or rows.shape[1] < 15
            or not torch.isfinite(rows).all()):
        raise ValueError(f"expected finite CPU BF16 [{n}, H >= 15]")
    return rows.double()


def basis(rows16):
    """Return mean [H], orthonormal basis [H,15], and JSON diagnostics.

    Centering makes row 16 the negative sum of rows 1..15. Reject rank loss
    rather than treating the extra QR columns as measured support directions.
    """
    z = _input(rows16, 16)
    mu = z.mean(0)
    centered = z - mu
    q, r = torch.linalg.qr(centered[:15].T, mode="reduced")
    sv = torch.linalg.svdvals(r)
    rank = int((sv > sv[0] * z.shape[1] * _EPS).sum())
    if rank != 15:
        raise ValueError(f"centered support rank {rank}, expected 15")
    orth = (q.T @ q - torch.eye(15, dtype=q.dtype, device=q.device)).abs().max()
    residual = (centered - (centered @ q) @ q.T).norm() / centered.norm()
    if not (orth < 1e-10 and residual < 1e-10):
        raise ValueError("QR orthogonality or span check failed")
    return mu, q, dict(rank=rank, orth_error=float(orth), span_error=float(residual),
                       condition=float(sv[0] / sv[-1]))


def _norm(x):
    return x.norm(dim=-1, keepdim=True)


def _dot(x, y):
    return (x * y).sum(-1, keepdim=True)


def _tangent(delta, pole, scale):
    t = delta - pole * _dot(delta, pole)
    t -= pole * _dot(t, pole)
    size = _norm(t)
    ok = size > 128 * _EPS * scale
    return t / torch.where(ok, size, 1.), ok


def _cosines(tangents):
    result = {}
    for i, j in combinations(tangents, 2):
        (ti, vi), (tj, vj) = tangents[i], tangents[j]
        cos = _dot(ti, tj).clamp(-1, 1).flatten().tolist()
        result[i+j] = [c if ok else None for c, ok in zip(cos, (vi & vj).flatten().tolist())]
    return result


def project(query, ref, self_ref=None, foreign=None):
    """Return ({arm: BF16 [12,H]}, JSON audit). Only query and ref produce r.

    a is identity, p reflects r about x. Optional s/f use the tangent of
    minus their own centered projection with the target angle of r. All
    operations are rowwise. A collapsed target returns identity, valid=False.
    Zero and pi doses need no tangent. For other doses, an undefined control
    tangent disables that control alone, preserving the original row.

    theta is the FP64 dose in radians, angle is measured after BF16 rounding,
    norm_error is absolute relative error. share is ||v||²/||x-mu||²,
    cos compares unit tangents before rounding, actual_cos after rounding.
    Undefined fractions and cosines are null. overlap is the mean squared
    cosine of principal angles, ||Q_i'Q_j||_F² / 15.
    """
    x = _input(query, 12)
    size = _norm(x)
    if (size == 0).any():
        raise ValueError("a zero query has no angular reference")
    u = x / size
    bases, stats, shares, tangents = {}, {}, {}, {}

    def projection(name, rows):
        if rows.shape != (16, x.shape[1]):
            raise ValueError("support and query must have the same width")
        mu, q, info = basis(rows)
        bases[name], stats[name] = q, info
        d = x - mu
        v = (d @ q) @ q.T
        den = _dot(d, d)
        share = (_dot(v, v) / torch.where(den > 0, den, 1.)).clamp(0, 1)
        shares[name] = [a if ok else None for a, ok in zip(
            share.flatten().tolist(), (den > 0).flatten().tolist())]
        tangents[name] = _tangent(-v, u, torch.maximum(size, _norm(d)))
        return v

    # Finish the deployable transformation before examining either control.
    v = projection("r", ref)
    y = x - v
    ys = _norm(y)
    ok = ys > 128 * _EPS * torch.maximum(size, _norm(v))
    axis = _dot(y, u)
    axial = ~tangents["r"][1]
    # Snap only numerically axial endpoints to +/-x, also preserving zero-dose bits.
    endpoint = torch.where(ok & (axis < 0), -x, x)
    radial = torch.where(ok & ~axial, y * (size / torch.where(ok, ys, 1.)), endpoint)
    mirror = torch.where(ok & ~axial, 2 * _dot(radial, u) * u - radial, endpoint)
    theta = 2 * torch.atan2(_norm(radial - x), _norm(radial + x))
    outputs = dict(a=query.clone(), r=radial.bfloat16(), p=mirror.bfloat16())
    validity = dict(a=torch.ones_like(ok), r=ok, p=ok)
    for name, rows in (("s", self_ref), ("f", foreign)):
        if rows is None:
            continue
        projection(name, rows)
        t, defined = tangents[name]
        validity[name] = ok & (axial | defined)
        rotated = size * (u * theta.cos() + t * theta.sin())
        outputs[name] = torch.where(ok & ~axial & defined, rotated,
                                    torch.where(axial, endpoint, x)).bfloat16()

    overlap = {i+j: float(((bases[i].T @ bases[j]).square().sum()/15).clamp(0, 1))
               for i, j in combinations(bases, 2)}
    angles, errors, changed, actual = {}, {}, {}, {}
    for name, out in outputs.items():
        rounded = out.double()
        length = _norm(rounded)
        if not torch.isfinite(rounded).all() or (length == 0).any():
            raise ValueError(f"invalid BF16 row for {name}")
        direction = rounded / length
        angles[name] = 2 * torch.atan2(_norm(direction-u), _norm(direction+u))
        errors[name] = (length / size - 1).abs()
        changed[name] = (out != query).any(-1)
        if name != "a":
            actual[name] = _tangent(rounded - x, u, size)

    metrics = dict(angle=angles, norm_error=errors, changed=changed, valid=validity)
    columns = {k: {a: val.flatten().tolist() for a, val in m.items()} for k, m in metrics.items()}
    columns.update(share=shares, cos=_cosines(tangents), actual_cos=_cosines(actual))
    records = [dict(theta=dose, **{k: {a: vals[i] for a, vals in m.items()}
                                   for k, m in columns.items()})
               for i, dose in enumerate(theta.flatten().tolist())]
    return outputs, dict(basis=stats, overlap=overlap, rows=records)
