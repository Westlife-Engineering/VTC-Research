"""V4. Contract y towards x, with a matched change of tangent as the control.

Each row is one merger output. Geometry uses FP64. Hash and score the actual
BF16 rows, using exactly the S9 FP32 reduction for A. All angles are in radians.
"""
import hashlib
import json
import math
import re

import torch

from .runlog import tensor_digest

WIDTH = 3584
ARMS = tuple("hbfd")
_PRE = 1.e-10
_POST = .005  # Unit roundoff of normal BF16 values is 1/256.


def _require(ok, reason):
    if not ok:
        raise ValueError("V4: " + reason)


def _finite(v):
    return type(v) is float and math.isfinite(v)


def _sha(s):
    return type(s) is str and re.fullmatch("[a-f0-9]{64}", s)


def _checksum(record):
    raw = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _design(cells, delta, amplitude):
    _require(type(cells) is list and all(type(i) is int and 0 <= i < 576 for i in cells)
             and cells == sorted(set(cells)), "expected unique ascending raster cells")
    n = len({6 * (i // 96) + (i % 24) // 4 for i in cells})
    _require(2 <= n <= 34 and n % 2 == 0 and len(cells) == 16*n, "incomplete U windows")
    _require(_finite(delta) and _finite(amplitude) and amplitude >= 0, "invalid V2 inputs")
    return dict(schema="e002/magnitude-op-v1", columns=WIDTH, roll=WIDTH//2,
                cells_sha=tensor_digest(torch.tensor(cells, dtype=torch.long)),
                delta=delta, amplitude=amplitude)


def _rates(delta):
    h, f = math.exp(-abs(delta)/2), math.exp(-.08)
    return dict(x=0., r=1., h=h, b=h, f=f, d=f)


def _norm(v):
    return torch.linalg.vector_norm(v, dim=1, keepdim=True)


def _dot(a, b):
    return (a*b).sum(1, keepdim=True)


def _directions(a, r, e, step, length):
    """Unit-step geometry from y=r towards x=a, before the dose multiplier."""
    # Remove a multiple of y before projection. BF16 products are exact in
    # FP64, so an exactly radial row leaves an exact zero, even for x == y.
    i = r.abs().argmax(1, keepdim=True)
    pivot = r.gather(1, i)
    t = (a * pivot - r * a.gather(1, i)) / pivot
    t = t - _dot(t, e)*e
    size = _norm(t)
    active = size > 0
    u = t / torch.where(active, size, 1.)
    w = u.roll(WIDTH//2, dims=1)
    for _ in range(2):
        w = w - _dot(w, e)*e
        w = w - _dot(w, u)*u
    nw = _norm(w)
    _require((~active | (nw > _PRE)).all(), "degenerate rolled tangent")
    w = w / torch.where(active, nw, 1.)
    radial = _dot(step, e)
    redirected = size*w
    scale = torch.where(length > 0, length, 1.)
    errors = (_dot(u, e), _dot(w, e), _dot(w, u), _norm(w) - active.double(),
              _norm(step - radial*e - size*u) / scale, (_norm(radial*e + redirected)-length) / scale)
    defect = float(torch.stack(errors).abs().max())
    _require(defect < _PRE, "blind projection or step length")
    return redirected, size, int((~active).sum()), defect


def _polar(v, e):
    norm = _norm(v)
    unit = v / norm
    return norm, 2 * torch.atan2(_norm(unit-e), _norm(unit+e))


def _dose(z, x32, r, e, rate, target, pre_error):
    """Distances, rotations and changed_rows are relative to y. A uses x."""
    length, norm, angle = target
    actual = z.double()
    nz, theta = _polar(actual, e)
    dist = _norm(actual-r)
    err = (z.float()-x32).abs()
    values = torch.stack((err.mean(), dist.square().sum(), dist.mean(), nz.mean(), theta.mean(),
                          (dist-length).abs().max(), (nz/norm-1).abs().max(), (theta-angle).abs().max(),
                          (dist > 0).sum(), (err.amax(1) > 0).sum(), pre_error))
    a, dose2, l2, nz, theta, de, ne, ae, changed, changed_x, defect = values.tolist()
    return {"sha": tensor_digest(z), "lambda": rate, "A": a, "dose2": dose2,
            "l2_mean": l2, "norm_mean": nz, "angle_mean": theta, "l2_error_max": de,
            "norm_error_max": ne, "angle_error_max": ae, "changed_rows": int(changed),
            "changed_x_rows": int(changed_x), "pre_error_max": defect}


@torch.no_grad()
def build(x, y, cells, delta, amplitude):
    """Return h/b (adaptive) and f/d (fixed), plus a compact per-image witness."""
    trace = _design(cells, delta, amplitude)
    _require(isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor)
             and x.dtype == y.dtype == torch.bfloat16 and x.device == y.device
             and x.shape == y.shape == (len(cells), WIDTH), "expected matching BF16 U matrices")
    x32, y32 = x.contiguous().float(), y.contiguous().float()
    _require(float((y32-x32).abs().mean()) == amplitude, "S9 FP32 amplitude mismatch")
    a, r = x32.double(), y32.double()
    nx, ny = _norm(a), _norm(r)
    _require(((nx > 0) & (ny > 0) & nx.isfinite() & ny.isfinite()).all(), "invalid x/y norm")
    e, step = r/ny, a-r
    length = _norm(step)
    redirected, size, rows, defect = _directions(a, r, e, step, length)
    x_parallel = _dot(a, e)
    rates, outputs, dose = _rates(delta), {}, {}
    for arm, z, v in (("x", x, a), ("r", y, r)):
        target = ((1-rates[arm])*length, *_polar(v, e))
        dose[arm] = _dose(z, x32, r, e, rates[arm], target, r.new_zeros(()))

    for true, control in (("h", "b"), ("f", "d")):
        rate = rates[true]
        q = 1-rate
        if q == 0.:
            for arm in (true, control):
                outputs[arm], dose[arm] = y.clone(), dict(dose["r"])
            continue
        # The target is computed from scalar geometry independently of the
        # output vectors. Both arms must match it on every row before rounding.
        # Weight the endpoints separately. Subtracting q times a large
        # radial step from ny can lose the entire x component at q near 1.
        along, across = rate*ny + q*x_parallel, q*size
        target = q*length, torch.hypot(along, across), torch.atan2(across, along)
        # Anchor at the closer endpoint to avoid cancellation. Preserve
        # y's signed zeros on unchanged coordinates for exact replay.
        line = r + q*step if rate >= .5 else a - rate*step
        line = torch.where(step == 0, r, line)
        for arm in (true, control):
            ideal = line if arm == true else torch.where(size == 0, line, along*e + q*redirected)
            nz, theta = _polar(ideal, e)
            checks = ((_norm(ideal-r)-target[0]) / torch.maximum(nx, ny),
                      nz/target[1]-1, theta-target[2])
            pre = torch.stack(checks).abs().max()
            z = ideal.bfloat16()
            outputs[arm] = z
            dose[arm] = _dose(z, x32, r, e, rate, target, pre)
        del ideal, line
    trace.update(radial_rows=rows, projection_error_max=defect, dose=dose)
    _check(dose, len(cells), rates, amplitude, rows)
    trace["checksum"] = _checksum(trace)
    return outputs, trace


def _check(dose, n, rates, amplitude, rows):
    _require(type(dose) is dict and dose.keys() == rates.keys(), "dose coverage")
    fields = {"lambda", "A", "dose2", "l2_mean", "norm_mean", "angle_mean", "l2_error_max",
              "norm_error_max", "angle_error_max", "pre_error_max"}
    counts = {"changed_rows", "changed_x_rows"}
    for arm, d in dose.items():
        _require(type(d) is dict and d.keys() == fields | counts | {"sha"} and _sha(d["sha"])
                 and all(_finite(d[k]) and d[k] >= 0 for k in fields)
                 and all(type(d[k]) is int and 0 <= d[k] <= n for k in counts),
                 "malformed dose in " + arm)
        _require(d["lambda"] == rates[arm] and d["norm_mean"] > 0 and d["angle_mean"] <= math.pi+1.e-12
                 and d["pre_error_max"] < _PRE and max(d["norm_error_max"], d["angle_error_max"]) < _POST,
                 "angle, norm or pre-rounding geometry in " + arm)
        l2, dist = d["l2_mean"], math.sqrt(d["dose2"])
        _require(math.sqrt(n)*l2 <= dist*(1+1.e-12) and dist <= n*l2*(1+1.e-12)
                 and (d["changed_rows"] == 0) == (dist == 0)
                 and (d["changed_x_rows"] > 0 or d["A"] == 0), "post-rounding changes in " + arm)

    x, r = dose["x"], dose["r"]
    _require(r["A"] == amplitude and x["A"] == r["dose2"] == r["angle_mean"] == 0
             and x["changed_x_rows"] == r["changed_rows"] == 0 and x["changed_rows"] == r["changed_x_rows"]
             and n - x["changed_rows"] <= rows and (x["sha"] != r["sha"] or x["changed_rows"] == 0)
             and all(d[k] == 0 for d in (x, r) for k in fields if k.endswith("_error_max")),
             "endpoint doses")
    for arm in ARMS:
        d = dose[arm]
        q = 1-rates[arm]
        # Triangle inequality on the rowwise distance residuals, including
        # the case where every movement disappears after BF16 rounding.
        slack = 1.e-12 * max(x["norm_mean"], r["norm_mean"])
        bound = d["l2_error_max"] + slack
        _require(abs(d["l2_mean"] - q*x["l2_mean"]) <= bound
                 and abs(math.sqrt(d["dose2"]) - q*math.sqrt(x["dose2"])) <= math.sqrt(n)*bound,
                 "inconsistent L2 dose in " + arm)
        # Mean absolute change is bounded by mean row L2 / sqrt(width).
        # Allow FP32 reduction error in A and BF16 rounding of the true line.
        eps = 1.e-5 * max(amplitude, d["A"])
        _require(abs(d["A"] - amplitude) <= d["l2_mean"]/math.sqrt(WIDTH) + eps,
                 "inconsistent A vs L2 in " + arm)
        if arm in "hf":
            _require(d["A"] <= amplitude and abs(d["A"] - rates[arm]*amplitude) <=
                     _POST*d["norm_mean"]/math.sqrt(WIDTH) + eps, "off-line true contraction")
        _require(max(d["changed_rows"], d["changed_x_rows"]) <= x["changed_rows"]
                 <= d["changed_rows"] + d["changed_x_rows"], "changed row coverage")
        if q == 0:
            _require(d == r, "zero-dose replay")
        for ref, key in ((x, "changed_x_rows"), (r, "changed_rows")):
            if d["sha"] == ref["sha"] or d[key] == 0:
                _require(d[key] == 0 and all(d[k] == ref[k] for k in
                         ("A", "dose2", "l2_mean", "angle_mean", "norm_mean")), "endpoint alias")
    for a, b in (("h", "b"), ("f", "d")):
        t, u = dose[a], dose[b]
        _require(abs(t["angle_mean"] - u["angle_mean"]) <= t["angle_error_max"] + u["angle_error_max"] + 1.e-12
                 and abs(t["norm_mean"] - u["norm_mean"]) <=
                 (t["norm_error_max"] + u["norm_error_max"] + 1.e-12)*max(t["norm_mean"], u["norm_mean"])/(1-_POST)
                 and (rows < n or t == u), "matched blind geometry")
    if rates["h"] == rates["f"]:
        _require(dose["h"] == dose["f"] and dose["b"] == dose["d"], "equal-dose replay")


def validate(witness, cells, x_hash, y_hash, delta, amplitude):
    """Verify compact metadata. Bind the returned hashes to the actual LLM inputs.

    Replay with the raw endpoints is required to recompute projection geometry.
    """
    expected = _design(cells, delta, amplitude)
    _require(_sha(x_hash) and _sha(y_hash) and type(witness) is dict
             and witness.keys() == expected.keys() | {"dose", "radial_rows", "projection_error_max", "checksum"}
             and all(type(witness[k]) is type(v) and witness[k] == v for k, v in expected.items()),
             "design or V2 provenance")
    rows, defect = witness["radial_rows"], witness["projection_error_max"]
    _require(type(rows) is int and 0 <= rows <= len(cells) and _finite(defect) and 0 <= defect < _PRE,
             "projection witness")
    dose = witness["dose"]
    _check(dose, len(cells), _rates(delta), amplitude, rows)
    _require(dose["x"]["sha"] == x_hash and dose["r"]["sha"] == y_hash, "endpoint hashes")
    _require(witness["checksum"] == _checksum({k: v for k, v in witness.items() if k != "checksum"}),
             "witness checksum")
    return {a: dict(dose[a]) for a in ("x", "r", *ARMS)}
