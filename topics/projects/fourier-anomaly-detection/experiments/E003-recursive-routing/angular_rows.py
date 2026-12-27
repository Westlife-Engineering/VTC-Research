"""R115. One raster, fixed correspondences, no search or selection."""
from __future__ import annotations

from hashlib import sha256
import json
import math

import torch


MODES = ("out", "in", "shift", "double")
N, D = SHAPE = (576, 3584)
EPS = 1e-8
VECTOR_TOL = .005
ANGLE_TOL = .005
NORM_TOL = .0045
REPORT_TOL = 1e-5
_LOCAL = ("query_norm", "reference_norm", "same_ray", "opposite_ray", "half", "tangent")
_REASONS = (*_LOCAL, "source", "projected", "result_norm")
_STATS = ("angle_mean", "angle_max", "norm_mean", "norm_max")


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _rows(x):
    _check(isinstance(x, torch.Tensor) and x.shape == SHAPE and x.dtype == torch.bfloat16
           and x.layout == torch.strided and x.device.type in ("cpu", "cuda"),
           "expected a single BF16 raster [576,3584]")
    return x.detach().contiguous()


def _sha(x):
    buf = x.detach().contiguous().view(torch.uint8).cpu().numpy()
    return sha256(memoryview(buf).cast("B")).hexdigest()


def _receipt(info):
    payload = {k: v for k, v in info.items() if k != "receipt_sha"}
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def _norm(x):
    return torch.linalg.vector_norm(x, dim=1, keepdim=True)


def _roll(x):
    return torch.roll(x.reshape(24, 24, -1), shifts=(12, 12), dims=(0, 1)).reshape_as(x)


def _ray(q, n):
    # Raw BF16 significands multiply exactly in the normal FP32 range.
    # Avoid interpreting a rounded dot(u,u)<1 as a meaningful tangent.
    idx = q.abs().argmax(dim=1, keepdim=True)
    x, y = q.gather(1, idx), n.gather(1, idx)
    collinear = (x != 0) & (y != 0) & (q*y == n*x).all(dim=1, keepdim=True)
    positive = (x > 0) == (y > 0)
    return collinear & positive, collinear & ~positive


def _describe(original, unit, length, result, fallback):
    # Measure the actual *rounded* vector, not the nominal dose.
    y = result.float()
    n = _norm(y)
    v = y/n.clamp_min(torch.finfo(y.dtype).tiny)
    theta = 2*torch.atan2(_norm(unit-v), _norm(unit+v))
    rel = (n-length).abs()/length.clamp_min(EPS)
    changed = (original.view(torch.uint8) != result.view(torch.uint8)).any(dim=1, keepdim=True)
    values = torch.cat((theta, rel, changed.float()), dim=1).masked_fill(fallback, 0)
    _check(torch.isfinite(values).all() and torch.isfinite(n).all()
           and not (changed & fallback).any(), "invalid restored rows")
    angles, errors, diff = values.T.cpu().tolist()
    return dict(sha256=_sha(result), changed=int(sum(diff)),
                angle_mean=min(math.pi, math.fsum(angles)/N), angle_max=min(math.pi, max(angles)),
                norm_mean=math.fsum(errors)/N, norm_max=max(errors))


@torch.no_grad()
def build(query, reference):
    """Apply four interventions at once. All intermediate feature math is FP32."""
    query, reference = _rows(query), _rows(reference)
    _check(query.device == reference.device, "input devices differ")
    q, n = query.float(), reference.float()
    length, ordinary = _norm(q), _norm(n)
    _check(torch.isfinite(length).all() and torch.isfinite(ordinary).all(),
           "nonfinite input or overflowing FP32 norm")
    u, v = q/length.clamp_min(EPS), n/ordinary.clamp_min(EPS)
    valid = (length > EPS) & (ordinary > EPS)
    same, opposite = _ray(q, n)
    same, opposite = same & valid, opposite & valid
    c = (u*v).sum(dim=1, keepdim=True).clamp(-1., 1.)
    c = c.masked_fill(same, 1.).masked_fill(opposite, -1.)
    z = (c*u-v).masked_fill(same | opposite, 0.)
    a, zlen = ((1+c)*.5).sqrt(), _norm(z)
    masks = dict(query_norm=length <= EPS, reference_norm=ordinary <= EPS,
                 same_ray=same, opposite_ray=opposite,
                 half=valid & (a <= EPS), tangent=valid & (zlen <= EPS))
    bad = ~valid | masks["half"] | masks["tangent"]
    masks["source"] = _roll(bad)
    invalid = bad | masks["source"]
    # A source contributes its own pre-shift z only. Destination failures
    # do not recursively erase otherwise valid source tangents.
    moved = _roll(z)
    projected = moved-(moved*u).sum(dim=1, keepdim=True)*u
    plen = _norm(projected)
    masks["projected"] = ~invalid & (plen <= EPS)
    shifted = (projected/plen.clamp_min(EPS))*zlen
    scale = 2*a.clamp_min(EPS)
    center, half = a*u, z/scale
    candidates = {"out": center+half, "in": center-half,
                  "shift": center+shifted/scale, "double": c*u+z}
    lengths = {k: _norm(x) for k, x in candidates.items()}
    geometry = torch.cat((length, ordinary, c, a, zlen, plen, *lengths.values()), dim=1)
    _check(torch.isfinite(geometry).all(), "nonfinite angular geometry")
    invalid = invalid | masks["projected"]
    masks["result_norm"] = ~invalid & (geometry[:, 6:] <= EPS).any(dim=1, keepdim=True)
    fallback = invalid | masks["result_norm"]
    rows, stats = {}, {}
    for key in MODES:
        adjusted = (candidates[key]/lengths[key].clamp_min(EPS))*length
        out = torch.where(fallback, query, adjusted.to(torch.bfloat16)).contiguous()
        rows[key] = out
        stats[key] = _describe(query, u, length, out, fallback)
    flags = torch.cat([masks[k] for k in _REASONS], dim=1).cpu()
    reasons = {k: x.nonzero().flatten().tolist() for k, x in zip(_REASONS, flags.T, strict=True)}
    ids = fallback.flatten().nonzero().flatten().tolist()
    info = dict(query_sha=_sha(query), reference_sha=_sha(reference), geometry_sha=_sha(geometry),
                fallback=len(ids), fallback_rows=ids, reason_rows=reasons,
                reasons={k: len(v) for k, v in reasons.items()}, modes=stats)
    info["receipt_sha"] = _receipt(info)
    check_info(info)
    return rows, info


def _other(i):
    y, x = divmod(i, 24)
    return 24*((y+12) % 24)+(x+12) % 24


def _ids(ids):
    _check(isinstance(ids, list) and all(type(i) is int and 0 <= i < N for i in ids)
           and sorted(set(ids)) == ids, "invalid raster IDs")
    return set(ids)


def _hash(value):
    _check(isinstance(value, str) and len(value) == 64
           and all(c in "0123456789abcdef" for c in value), "bad digest")


def check_info(info):
    """Check a JSON receipt without tensors. Full geometric verification is audit()."""
    _check(info["receipt_sha"] == _receipt(info), "angular receipt changed")
    for key in ("query_sha", "reference_sha", "geometry_sha"):
        _hash(info[key])
    off = _ids(info["fallback_rows"])
    _check(type(info["fallback"]) is int and info["fallback"] == len(off), "wrong fallback count")
    _check(set(info["reason_rows"]) == set(info["reasons"]) == set(_REASONS), "missing reasons")
    flags = {k: _ids(info["reason_rows"][k]) for k in _REASONS}
    for k, group in flags.items():
        _check(type(info["reasons"][k]) is int and len(group) == info["reasons"][k],
               "wrong reason count")
    own = set().union(*(flags[k] for k in _LOCAL))
    _check(off == set().union(*flags.values()), "wrong fallback mask")
    _check(flags["source"] == {_other(i) for i in own}, "wrong shifted source")
    _check(not (flags["same_ray"] & flags["opposite_ray"])
           and (flags["same_ray"] | flags["opposite_ray"]) <= flags["tangent"]
           and flags["opposite_ray"] <= flags["half"], "invalid collinear rows")
    _check(not flags["projected"] & (own | flags["source"]), "invalid projection reason")
    stats = info["modes"]
    _check(set(stats) == set(MODES), "missing output")
    for k, s in stats.items():
        _hash(s["sha256"])
        _check(type(s["changed"]) is int and 0 <= s["changed"] <= N-len(off), "wrong change count")
        _check((s["changed"] == 0) == (s["sha256"] == info["query_sha"]), "change/hash mismatch")
        _check(all(type(s[t]) in (float, int) and math.isfinite(s[t]) for t in _STATS),
               "nonfinite row statistics")
        _check(0 <= s["norm_mean"] <= s["norm_max"] <= NORM_TOL, "norm drift")
        limit = math.pi if k == "double" else math.pi/2+ANGLE_TOL
        _check(0 <= s["angle_mean"] <= s["angle_max"] <= limit, "angular drift")
    for field in ("angle_mean", "angle_max"):
        angle = stats["out"][field]
        _check(all(abs(stats[k][field]-angle) <= 2*ANGLE_TOL for k in ("in", "shift"))
               and abs(stats["double"][field]-2*angle) <= 3*ANGLE_TOL, "unmatched rotations")
    return True


def _length64(x):
    return x.square().sum(dim=1, keepdim=True).sqrt()


def _angle64(u, v):
    """Stable at either end of the unit sphere."""
    return 2*torch.atan2(_length64(u-v), _length64(u+v))


def _flags64(info, q, n, lq, ln, theta, projected):
    """Validate fallback causes independently of the FP32 distance reduction."""
    mask = torch.zeros(N, 1, dtype=torch.bool)
    flags = {}
    for k, ids in info["reason_rows"].items():
        flag = torch.zeros_like(mask)
        flag[ids] = True
        flags[k] = flag
        mask |= flag
    for key, length in (("query_norm", lq), ("reference_norm", ln)):
        # Only threshold-neighboring values can depend on the reduction order.
        wrong = (length <= EPS) != flags[key]
        _check(not (wrong & ((length-EPS).abs() > EPS*REPORT_TOL)).any(), key)
    valid = ~(flags["query_norm"] | flags["reference_norm"])
    # Independent pivot on the *reference* in FP64, before normalization.
    pivot = n.abs().argmax(dim=1, keepdim=True)
    x, y = q.gather(1, pivot), n.gather(1, pivot)
    line = valid & (q*y == n*x).all(dim=1, keepdim=True)
    _check(torch.equal(flags["same_ray"], line & (x*y > 0))
           and torch.equal(flags["opposite_ray"], line & (x*y < 0)), "wrong raw ray")
    _check(not ((flags["half"] | flags["tangent"]) & ~valid).any(), "invalid norm flags")
    _check(not (flags["half"] & ((1+theta.cos()) > REPORT_TOL)).any(), "false half-angle fallback")
    _check(not (flags["tangent"] & (theta.sin().abs() > REPORT_TOL)).any(), "false tangent fallback")
    _check(not (flags["projected"] & (projected > REPORT_TOL)).any(), "false projected fallback")
    _check(not (flags["result_norm"] & ((1+theta.cos()) > REPORT_TOL)).any(), "false output fallback")
    return mask


@torch.no_grad()
def audit(query, reference, rows, info):
    """Independent CPU FP64 great-circle reference. Accept CPU copies of GPU outputs."""
    check_info(info)
    _check(set(rows) == set(MODES), "wrong modes")
    qb, nb = _rows(query).cpu(), _rows(reference).cpu()
    _check(_sha(qb) == info["query_sha"] and _sha(nb) == info["reference_sha"],
           "different input image or reference")
    q, n = qb.double(), nb.double()
    lq, ln = _length64(q), _length64(n)
    _check(torch.isfinite(lq).all() and torch.isfinite(ln).all(), "nonfinite inputs")
    u, v = q/lq.clamp_min(1e-100), n/ln.clamp_min(1e-100)
    theta = _angle64(u, v)
    # Tangent T points *towards* the reference. Unlike build(), solve the
    # half-angle from the chord and generate rotations by sine and cosine.
    t = v-(u*v).sum(dim=1, keepdim=True)*u
    t /= _length64(t).clamp_min(1e-100)
    source = torch.tensor([_other(i) for i in range(N)], dtype=torch.long)
    moved = (-theta.sin()*t).index_select(0, source)
    moved -= (moved*u).sum(dim=1, keepdim=True)*u
    projected = _length64(moved)
    moved /= projected.clamp_min(1e-100)
    fallback = _flags64(info, q, n, lq, ln, theta, projected)
    active = ~fallback
    count = int(active.sum())
    _check(count == N-info["fallback"], "inconsistent active rows")
    del q, n, v
    summary = {}
    for k in MODES:
        data = _rows(rows[k]).cpu()
        record = info["modes"][k]
        _check(_sha(data) == record["sha256"], f"{k} output hash mismatch")
        changed = (data.view(torch.uint8) != qb.view(torch.uint8)).any(dim=1, keepdim=True)
        _check(int(changed.sum()) == record["changed"] and not (changed & fallback).any(),
               f"{k} changed count or fallback identity")
        y = data.double()
        length = _length64(y)
        _check(torch.isfinite(length).all() and not ((length == 0) & active).any(),
               f"{k} invalid output norm")
        direction = y/length.clamp_min(1e-100)
        deviation = ((length-lq).abs()/lq.clamp_min(1e-100)).masked_fill(fallback, 0.)
        angle = _angle64(u, direction).masked_fill(fallback, 0.)
        actual = (angle.mean(), angle.max(), deviation.mean(), deviation.max())
        for field, value in zip(_STATS, actual, strict=True):
            _check(abs(float(value)-record[field]) <= REPORT_TOL, f"{k} {field} drift")
        dose = theta if k == "double" else theta/2
        axis = moved if k == "shift" else t if k == "in" else -t
        sine = dose.sin()
        expected = dose.cos()*u+sine*axis
        relative = _length64(y/lq.clamp_min(1e-100)-expected).masked_fill(fallback, 0.)
        error = torch.maximum((angle-dose).abs(), _angle64(direction, expected)).masked_fill(fallback, 0.)
        _check(deviation.max() <= NORM_TOL, f"{k} norm drift")
        _check(relative.max() <= VECTOR_TOL, f"{k} displacement vector drift")
        _check(error.max() <= ANGLE_TOL, f"{k} angular drift")
        resolvable = active & (sine > VECTOR_TOL)
        if k == "shift":
            resolvable &= projected > REPORT_TOL
        along = (direction*axis).sum(dim=1, keepdim=True)
        _check(not ((along <= 0) & resolvable).any(), f"{k} reversed tangent")
        signed = int(resolvable.sum())
        summary[k] = dict(relative_max=float(relative.max()), angle_error_max=float(error.max()),
                          norm_max=float(deviation.max()), direction_checked=signed,
                          unresolved=count-signed)
    return dict(rows=N, checked=count, fallback=N-count, modes=summary)
