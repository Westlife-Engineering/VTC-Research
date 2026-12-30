"""C3. Signed 30-degree turns of the open tangent towards five donor axes.

All geometry is rowwise FP64. Report the actual BF16 inputs. Angle units are
radians. Rates, L2 means and targets count every U row, including no-ops.
Cosine and turn means count eligible rows, with zero change for an undefined
post-rounding tangent. Empty means are zero. No sample is dropped for low dose.
"""
import base64
import hashlib
import math
import zlib

import numpy as np
import torch

from .inc_recipient_op import _layout, _identity, _checksum, _sha
from .runlog import tensor_digest

WIDTH = 3584
AXES = "aowfb"
ARMS = tuple(k + s for k in AXES for s in "pm")
TURN = math.pi / 6
_C, _S = math.cos(TURN), .5
_PRE = 1.e-9
_RATIO = .05
_TANGENT = 1.e-5


def _require(ok, why):
    if not ok:
        raise ValueError("C3: " + why)


def _design(cells):
    windows, _, maps = _layout(cells)
    order = maps["f"]
    channels = torch.arange(WIDTH).roll(WIDTH // 2)
    return dict(schema="e002/normal-axis-op-v1", columns=WIDTH, roll=WIDTH // 2,
                windows=windows, cells_sha=tensor_digest(torch.tensor(cells, dtype=torch.long)),
                permutation_sha=dict(f=tensor_digest(order), b=tensor_digest(channels)),
                turn=TURN, min_ratio=_RATIO, min_tangent=_TANGENT), order


def _norm(x):
    return torch.linalg.vector_norm(x, dim=1, keepdim=True)


def _dot(x, y):
    return (x * y).sum(1, keepdim=True)


def _safe(n):
    return torch.where(n > 0, n, 1.)


def _project(x, e):
    p = x - _dot(x, e) * e
    return p - _dot(p, e) * e


def _axes(donors, order, e, t, eligible):
    delta = {k: y.double() - x.double() for k, (x, y) in donors.items()}
    delta["f"] = delta["a"].index_select(0, order)
    delta["b"] = delta["a"].roll(WIDTH // 2, 1)
    _require(torch.equal(delta["f"].index_select(0, order), delta["a"])
             and torch.equal(delta["b"].roll(WIDTH // 2, 1), delta["a"]), "donor permutation")
    axes, sources = {}, {}
    for k in AXES:
        d = delta.pop(k)
        tangent = _project(d, e)
        h = _project(tangent, t)
        size = _norm(h)
        ratio = size / _safe(_norm(d))
        eligible = eligible & (ratio >= _RATIO)
        axes[k] = tangent / _safe(_norm(tangent)), h / _safe(size), ratio
        sources[k] = tensor_digest(d)
    return axes, sources, eligible


def _dose(arm, sign, x, y, e, t, length, axis, eligible, rows):
    u, h, ratio = axis
    ny, dx = _norm(y), _norm(y - x)
    # Anchor at y to avoid subtracting off the radial component a second time.
    movement = length * eligible
    target = movement * (2 * math.sin(TURN / 2))
    ideal = y + movement * ((_C - 1) * t + sign * _S * h)
    step = (ideal - y) / _safe(movement)
    # Check both coordinates, not just the unsigned angle. Each arm must
    # have the same ideal distance from both original endpoints on every row.
    checks = (_dot(h, e), _dot(h, t), _norm(h) - 1, _dot(step, e),
              _dot(step, t) - (_C - 1), _dot(step, h) - sign * _S,
              (_norm(ideal) - ny) / _safe(ny), (_norm(ideal - y) - target) / _safe(length),
              (_norm(ideal - x) - dx) / _safe(dx))
    defect = torch.where(eligible, torch.stack(checks).abs(), 0.).max()
    z = torch.where(eligible, ideal, y).bfloat16()
    a = z.double()
    distance, distance_x = _norm(a - y), _norm(a - x)
    tangent = _project(a, e)
    size = _norm(tangent)
    defined = eligible & (size > 1.e-14 * _norm(a))
    actual = tangent / _safe(size)
    natural = _dot(t, u).clamp(-1, 1)
    delta = torch.where(defined, _dot(actual, u).clamp(-1, 1) - natural, 0.)
    turn = torch.where(defined, 2 * torch.atan2(_norm(actual - t), _norm(actual + t)), 0.)
    theta = torch.atan2(size, _dot(a, e))
    baseline = torch.atan2(length, _dot(y, e))
    changed = distance > 0
    effective = defined & changed & (sign * delta > 0)
    n = eligible.sum()

    def mean(v):
        return torch.where(eligible, v, 0.).sum() / _safe(n.double())

    norm_error = (_norm(a) - ny).abs() / _safe(ny)
    angle_error = (theta - baseline).abs()
    rows[arm[0] + "_natural_cos"] = natural
    rows[arm[0] + "_residual_ratio"] = ratio
    rows.update(target_l2=target, target_x_l2=dx)
    for key, value in dict(cos_delta=delta, l2=distance, x_l2=distance_x, turn=turn,
                           norm_error=norm_error, angle_error=angle_error, defined=defined).items():
        rows[arm + "_" + key] = value
    values = dict(eligible_rows=n, changed_rows=changed.sum(), changed_x_rows=(distance_x > 0).sum(),
                  effective_rows=effective.sum(), defined_rows=defined.sum(),
                  natural_cos_mean=mean(natural), residual_ratio_mean=mean(ratio),
                  cos_delta_mean=mean(delta), turn_mean=mean(turn),
                  turn_error_max=torch.where(eligible, (turn - TURN).abs(), 0.).max(),
                  l2_mean=distance.mean(), target_l2_mean=target.mean(),
                  x_l2_mean=distance_x.mean(), target_x_l2_mean=dx.mean(),
                  l2_error_max=(distance - target).abs().max(),
                  x_l2_error_max=(distance_x - dx).abs().max(),
                  angle_error_max=angle_error.max(),
                  norm_error_max=norm_error.max(),
                  pre_error_max=defect)
    values = dict(zip(values, torch.stack(list(values.values())).tolist()))
    for key in _COUNTS:
        values[key] = int(values[key])
    for key in _RATES:
        values[key + "_fraction"] = values[key + "_rows"] / len(x)
    values.update(sha=tensor_digest(z), axis=arm[0], sign=sign)
    return z, values


@torch.no_grad()
def build(x, y, cells, donors):
    """Return ten BF16 matrices and their compact, JSON-safe witness."""
    trace, order = _design(cells)
    _require(type(donors) is dict and set(donors) == set("aow")
             and all(isinstance(v, (tuple, list)) and len(v) == 2 for v in donors.values()),
             "expected a/o/w endpoint pairs")
    tensors = [x, y, *(z for pair in donors.values() for z in pair)]
    _require(all(isinstance(z, torch.Tensor) and z.dtype == torch.bfloat16 and z.device == x.device
                 and z.shape == (len(cells), WIDTH) for z in tensors), "expected BF16 U matrices")
    _require(torch.stack([z.isfinite().all() for z in tensors]).all(), "non-finite input")
    a, r = x.double(), y.double()
    nx, ny = _norm(a), _norm(r)
    e = a / _safe(nx)
    center = _dot(r, e) * e
    tangent = _project(r, e)
    length = _norm(tangent)
    t = tangent / _safe(length)
    eligible = (nx > 0) & (ny > 0) & (length >= _TANGENT * ny)
    axes, sources, eligible = _axes(donors, order.to(x.device), e, t, eligible)

    # Check the geometric zero-turn identity before the bitwise BF16 replays.
    error = (_norm(center + length * t - r) / _safe(ny)).max()
    replay = dict(x=tensor_digest(_identity(a, r, a - r)),
                  y=tensor_digest(_identity(r, a, r - a)),
                  direction=tensor_digest(_identity(r, center, r - center)))
    trace.update(x_sha=tensor_digest(x), y_sha=tensor_digest(y), replay=replay,
                 projection_error_max=float(error), eligible_sha=tensor_digest(eligible),
                 donors={k: dict(x=tensor_digest(p), y=tensor_digest(q)) for k, (p, q) in donors.items()},
                 delta_sha=sources, dose={})
    outputs = {}
    rows = dict(eligible=eligible, tangent_ratio=torch.where(nx > 0, length / _safe(ny), 0.))
    for arm in ARMS:
        sign = 1 if arm[1] == "p" else -1
        outputs[arm], trace["dose"][arm] = _dose(arm, sign, a, r, e, t, length, axes[arm[0]], eligible, rows)
    raw = torch.cat([rows[k].float() for k in _COLUMNS]).cpu().numpy().astype("<f4", copy=False)
    trace["rows"] = base64.b64encode(zlib.compress(raw.tobytes(), level=1)).decode("ascii")
    trace["checksum"] = _checksum(trace)
    validate(trace, cells, trace["x_sha"], trace["y_sha"])
    return outputs, trace


_COUNTS = {"eligible_rows", "changed_rows", "changed_x_rows", "effective_rows", "defined_rows"}
_RATES = {"eligible", "changed", "effective"}
_METRICS = {"natural_cos_mean", "residual_ratio_mean", "cos_delta_mean", "turn_mean", "turn_error_max",
            "l2_mean", "target_l2_mean", "x_l2_mean", "target_x_l2_mean", "l2_error_max",
            "x_l2_error_max", "norm_error_max", "angle_error_max", "pre_error_max",
            *(k + "_fraction" for k in _RATES)}


def _check(dose, n, y_hash):
    _require(type(dose) is dict and set(dose) == set(ARMS), "arm coverage")
    for arm in ARMS:
        d = dose[arm]
        _require(type(d) is dict and d.keys() == _COUNTS | _METRICS | {"sha", "axis", "sign"}
                 and _sha(d["sha"]) and d["axis"] == arm[0] and type(d["sign"]) is int
                 and d["sign"] == (1 if arm[1] == "p" else -1)
                 and all(type(d[k]) is int and 0 <= d[k] <= n for k in _COUNTS)
                 and all(type(d[k]) is float and math.isfinite(d[k]) for k in _METRICS)
                 and all(d[k] >= 0 for k in _METRICS - {"natural_cos_mean", "cos_delta_mean"}),
                 "invalid dose " + arm)
        m = d["eligible_rows"]
        _require(d["effective_rows"] <= d["changed_rows"] <= m
                 and d["effective_rows"] <= d["defined_rows"] <= m
                 and all(d[k + "_fraction"] == d[k + "_rows"] / n for k in _RATES)
                 and (d["changed_rows"] > 0) == (d["l2_mean"] > 0)
                 and (d["changed_x_rows"] > 0) == (d["x_l2_mean"] > 0)
                 and (d["sha"] != y_hash or d["changed_rows"] == 0), "row counts " + arm)
        _require(d["pre_error_max"] < _PRE and d["norm_error_max"] <= .005
                 and d["angle_error_max"] <= .005 and d["turn_mean"] <= math.pi + 1.e-12
                 and abs(d["natural_cos_mean"]) <= 1 + 1.e-12 and abs(d["cos_delta_mean"]) <= 2 + 1.e-12
                 and d["residual_ratio_mean"] <= 1 + 1.e-12, "geometry " + arm)
        if m:
            _require(d["residual_ratio_mean"] >= _RATIO - 1.e-12 and d["target_l2_mean"] > 0
                     and abs(d["turn_mean"] - TURN) <= d["turn_error_max"] + 1.e-12, "turn " + arm)
        else:
            _require(d["sha"] == y_hash and all(d[k] == 0 for k in _METRICS -
                     {"x_l2_mean", "target_x_l2_mean"}), "ineligible replay " + arm)
        for key in ("l2", "x_l2"):
            target = d["target_" + key + "_mean"]
            _require(abs(d[key + "_mean"] - target) <= d[key + "_error_max"] + 1.e-12 * target,
                     "distance " + arm)
        _require(all(d[k] == dose["ap"][k] for k in ("eligible_rows", "target_l2_mean", "target_x_l2_mean"))
                 and all(d[k] == dose[arm[0] + "p"][k] for k in ("natural_cos_mean", "residual_ratio_mean")),
                 "unmatched arms " + arm)


def validate(witness, cells, x_hash, y_hash):
    """Check metadata. The caller binds donor endpoints and arm hashes to real inputs.

    Recomputing projections and delta hashes requires build() on the raw endpoints.
    """
    expected, _ = _design(cells)
    expected.update(x_sha=x_hash, y_sha=y_hash, replay=dict(x=x_hash, y=y_hash, direction=y_hash))
    _require(_sha(x_hash) and _sha(y_hash) and type(witness) is dict and witness.keys() == expected.keys()
             | {"projection_error_max", "eligible_sha", "donors", "delta_sha", "dose", "checksum", "rows"}
             and all(type(witness[k]) is type(v) and witness[k] == v for k, v in expected.items()),
             "design or replay")
    error, sources, donors = witness["projection_error_max"], witness["delta_sha"], witness["donors"]
    _require(type(error) is float and 0 <= error < _PRE and _sha(witness["eligible_sha"])
             and type(sources) is dict and set(sources) == set(AXES) and all(map(_sha, sources.values()))
             and type(donors) is dict and set(donors) == set("aow")
             and all(type(v) is dict and set(v) == {"x", "y"} and all(map(_sha, v.values()))
                     for v in donors.values()), "projection or source hashes")
    _check(witness["dose"], len(cells), y_hash)
    _require(witness["checksum"] == _checksum({k: v for k, v in witness.items() if k != "checksum"}),
             "witness checksum")
    _check_rows(unpack_rows(witness, cells), witness)
    return {k: dict(witness["dose"][k]) for k in ARMS}


_COLUMNS = (
    "eligible", "tangent_ratio", "target_l2", "target_x_l2",
    *(k + "_" + v for k in AXES for v in ("natural_cos", "residual_ratio")),
    *(k + "_" + v for k in ARMS for v in ("cos_delta", "l2", "x_l2", "turn", "norm_error",
                                         "angle_error", "defined")),
)


def unpack_rows(witness, cells):
    """Return FP32 diagnostic arrays in U order. Eligibility masks natural cosines."""
    count = len(_COLUMNS) * len(cells)
    _require(type(witness.get("rows")) is str, "row record")
    try:
        data = base64.b64decode(witness["rows"], validate=True)
        reader = zlib.decompressobj()
        raw = reader.decompress(data, 4 * count + 1)
    except (ValueError, zlib.error) as exc:
        raise ValueError("C3: row encoding") from exc
    _require(reader.eof and not reader.unused_data and len(raw) == 4 * count, "row dimensions")
    values = np.frombuffer(raw, dtype="<f4").reshape(len(_COLUMNS), len(cells))
    _require(np.isfinite(values).all(), "row values")
    return dict(zip(_COLUMNS, values))


def _check_rows(rows, witness):
    # FP32 is only for the audit copy. Allow half-ulp threshold ties and
    # compare scalar reductions against the original FP64 summaries.
    eligible = rows["eligible"].astype(bool)
    ratio = np.minimum.reduce([rows[k + "_residual_ratio"] for k in AXES])
    tangent = rows["tangent_ratio"]
    high = (ratio > _RATIO) & (tangent > _TANGENT)
    low = (ratio < _RATIO) | (tangent < _TANGENT)
    _require((eligible == rows["eligible"]).all()
             and hashlib.sha256(eligible.tobytes()).hexdigest() == witness["eligible_sha"]
             and not (high & ~eligible | low & eligible).any(), "eligibility mask")
    m = int(eligible.sum())
    target, target_x = rows["target_l2"], rows["target_x_l2"]
    _require(((target > 0) == eligible).all() and (target_x >= 0).all(), "target dose")

    def mean(x):
        return x[eligible].mean(dtype=np.float64) if m else 0.

    for arm, d in witness["dose"].items():
        def col(name):
            return rows[arm + "_" + name]

        change, turn, dy, dx = col("cos_delta"), col("turn"), col("l2"), col("x_l2")
        defined = col("defined").astype(bool)
        changed = dy > 0
        effective = changed & defined & (change * d["sign"] > 0)
        _require(m == d["eligible_rows"] and changed.sum() == d["changed_rows"]
                 and (dx > 0).sum() == d["changed_x_rows"] and defined.sum() == d["defined_rows"]
                 and effective.sum() == d["effective_rows"] and (defined == col("defined")).all()
                 and not ((defined | changed) & ~eligible).any() and (dx >= 0).all() and (dy >= 0).all()
                 and not (change[~defined] != 0).any() and not (turn[~defined] != 0).any(),
                 "row counts " + arm)
        actual = dict(natural_cos_mean=mean(rows[arm[0] + "_natural_cos"]),
                      residual_ratio_mean=mean(rows[arm[0] + "_residual_ratio"]),
                      cos_delta_mean=mean(change), turn_mean=mean(turn),
                      turn_error_max=np.abs(turn[eligible].astype(float) - TURN).max() if m else 0.,
                      norm_error_max=col("norm_error").max(), angle_error_max=col("angle_error").max(),
                      l2_mean=dy.mean(dtype=np.float64), target_l2_mean=target.mean(dtype=np.float64),
                      x_l2_mean=dx.mean(dtype=np.float64), target_x_l2_mean=target_x.mean(dtype=np.float64))
        _require(all(math.isclose(d[k], v, rel_tol=2.e-7, abs_tol=1.e-7) for k, v in actual.items()),
                 "row summaries " + arm)
        for key, dist, expected in (("l2", dy, target), ("x_l2", dx, target_x)):
            slack = 2.e-7 * max(float(dist.max()), float(expected.max())) + 1.e-44
            _require(abs(np.abs(dist - expected).max() - d[key + "_error_max"]) <= slack,
                     "row distance error " + arm)
