"""C1. Transfer only the tangent direction of the U-row change after merger.

Inputs and outputs use the same raster order. All calculations are FP32 except
the leave-window-out accumulation. Hash the actual BF16 bytes sent to the LLM.
"""
import hashlib
import json
import math
import re

import torch

from .runlog import tensor_digest

ARMS = tuple("hvfbdn")
LIMIT = .005
_EPS = 16 * torch.finfo(torch.float32).eps


def _require(ok, why):
    if not ok:
        raise ValueError("C1: " + why)


def _layout(cells):
    _require(type(cells) is list and all(type(i) is int and 0 <= i < 576 for i in cells)
             and cells == sorted(set(cells)), "expected unique ascending raster cells")
    win = [6 * (i // 96) + (i % 24) // 4 for i in cells]
    windows = sorted(set(win))
    w = len(windows)
    _require(12 <= w <= 34 and w % 2 == 0 and len(cells) == 16 * w,
             "expected 12–34 complete U windows, even count")
    row = {i: j for j, i in enumerate(cells)}
    slot = {k: j for j, k in enumerate(windows)}
    ids = [slot[k] for k in win]
    # Give each recipient the donor at its own offset in the opposite half.
    origins = [96 * (k // 6) + 4 * (k % 6) for k in windows]
    maps = dict(h=[row[i ^ 1] for i in cells],
                v=[row[24 * ((i // 24) ^ 1) + i % 24] for i in cells],
                f=[row[i - origins[j] + origins[(j + w // 2) % w]]
                   for i, j in zip(cells, ids)])
    return windows, torch.tensor(ids, dtype=torch.long), {
        a: torch.tensor(indices, dtype=torch.long) for a, indices in maps.items()}


def _design(cells, windows, maps, columns):
    _require(type(columns) is int and 2 <= columns <= 3584 and columns % 2 == 0,
             "expected an even number of channels")
    return dict(schema="e002/recipient-op-v1", columns=columns, roll=columns // 2,
                cells_sha=tensor_digest(torch.tensor(cells, dtype=torch.long)),
                windows=windows, mean_donors=len(cells) - 16,
                permutation_sha={a: tensor_digest(p) for a, p in maps.items()})


def _means(delta, ids):
    # Sum the two sides separately. Subtracting the recipient from a rounded
    # total could leak its own change into the nominally held-out mean.
    order = ids.argsort(stable=True).to(delta.device)
    grouped = delta.index_select(0, order).reshape(-1, 16, delta.size(1))
    sums = grouped.sum(dim=1, dtype=torch.float64)
    zero = sums.new_zeros(1, sums.size(1))
    left = torch.cat((zero, sums[:-1].cumsum(0)))
    right = torch.cat((sums[1:].flip(0).cumsum(0).flip(0), zero))
    return ((left + right) / (len(ids) - 16)).float()


def _norm(x):
    return torch.linalg.vector_norm(x, dim=1, keepdim=True)


def _project(v, e):
    # Reorthogonalize once in FP32 so that a large radial component does
    # not dictate the normalized direction when the tangent is small.
    t = v - (v * e).sum(dim=1, keepdim=True) * e
    return t - (t * e).sum(dim=1, keepdim=True) * e


def _identity(y, base, step):
    # TwoDiff: keep the low part lost when forming y-base, e.g. |y| << |base|.
    # This is ONLY for the two algebraic identities, never for a transferred arm.
    hi = y - base
    virtual = y - hi
    lo = (y - (hi + virtual)) + (virtual - base)
    restored = (base + step) + lo
    # Addition can lose the sign of exact zero. Preserve only that sign.
    return torch.where((y == 0) & (restored == 0), y, restored).bfloat16()


def _dose(arm, z, x, e, nx, ny, theta, original):
    """Measure after rounding. L2 is per row, also reported divided by ||x||."""
    actual = z.float()
    nz = _norm(actual)
    unit = actual / nz
    angle = 2 * torch.atan2(_norm(unit - e), _norm(unit + e))
    delta = actual - x
    l2 = _norm(delta)
    changed = (l2 > 0).sum()
    if arm == "n":
        # Norm-only has no prescribed tangent. Record the actual quantization
        # angle and a zero placeholder for cosine, excluded from direction stats.
        cosine = angle.new_zeros(())
        target = 0.
    else:
        tangent = _project(actual, e)
        cosine = ((tangent / _norm(tangent)) * original).sum(1).clamp(-1, 1).mean()
        target = theta
    values = torch.stack((angle.mean(), angle.min(), angle.max(), l2.mean(), (l2 / nx).mean(),
                          cosine, (nz / ny - 1).abs().max(), (angle - target).abs().max(), changed))
    mean, low, high, dist, rel, cos, ne, ae, count = values.tolist()
    return dict(sha=tensor_digest(z), angle_mean=mean, angle_min=low, angle_max=high,
                l2_mean=dist, rel_l2_mean=rel, tangent_cos_mean=cos,
                tangent_defined_fraction=float(arm != "n"), changed_rows=int(count),
                changed_fraction=count / len(x), norm_error_max=ne, angle_error_max=ae)


def _checksum(record):
    raw = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


@torch.no_grad()
def build(x, y, cells):
    """Generate h/v/f/b/d/n without changing x or y. Reject any degenerate direction."""
    windows, ids, maps = _layout(cells)
    _require(isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor)
             and x.dtype == y.dtype == torch.bfloat16 and x.device == y.device
             and x.shape == y.shape and x.ndim == 2 and len(x) == len(cells),
             "expected matching BF16 matrices on U")
    design = _design(cells, windows, maps, x.size(1))
    a, r = x.float(), y.float()
    nx, ny = _norm(a), _norm(r)
    _require(((nx > 0) & (ny > 0) & nx.isfinite() & ny.isfinite()).all(), "invalid x/y norm")
    e = a / nx
    delta = r - a
    center = (r * e).sum(1, keepdim=True) * e
    tangent = r - center
    s = _norm(tangent)
    _require((s > _EPS * ny).all(), "zero or degenerate original rotation")
    theta = 2 * torch.atan2(_norm(r / ny - e), _norm(r / ny + e))

    # Check the general projection against y independently, then exploit
    # P_e(y-x) = y-ce and s/||y-ce|| = 1 for the bitwise BF16 replay.
    natural = _project(delta, e)
    # The subtraction y-x has FP32 absolute error on the scale of the
    # larger endpoint. The actual BF16 norm check always uses ||y||.
    defect = float((_norm(center + s * (natural / _norm(natural)) - r) / torch.maximum(nx, ny)).max())
    _require(defect < 1.e-5, "original tangent reconstruction")
    x_hash, y_hash = tensor_digest(x), tensor_digest(y)
    replay = dict(add=tensor_digest(_identity(r, a, delta)),
                  direction=tensor_digest(_identity(r, center, tangent * (s / _norm(tangent)))))
    _require(replay["add"] == replay["direction"] == y_hash, "BF16 replay differs from y")

    means = _means(delta, ids)
    outputs = {}
    for arm in ARMS:
        if arm == "n":
            outputs[arm] = (ny * e).bfloat16()
            continue
        if arm in maps:
            source = delta.index_select(0, maps[arm].to(x.device))
        elif arm == "b":
            source = means.index_select(0, ids.to(x.device))
        else:
            source = delta.roll(design["roll"], dims=1)
        projected = _project(source, e)
        size = _norm(projected)
        _require((size > _EPS * _norm(source)).all(), f"zero or radial source in {arm}")
        outputs[arm] = (center + s * (projected / size)).bfloat16()

    original = _project(r, e)
    original = original / _norm(original)
    dose = {arm: _dose(arm, z, a, e, nx, ny, theta, original)
            for arm, z in dict(**outputs, r=y).items()}
    trace = dict(**design, x_sha=x_hash, y_sha=y_hash, replay=replay,
                 projection_error_max=defect, mean_sha=tensor_digest(means), dose=dose)
    _check_dose(dose, len(cells), y_hash)
    trace["checksum"] = _checksum(trace)
    return outputs, trace


def _sha(s):
    return isinstance(s, str) and re.fullmatch("[a-f0-9]{64}", s)


def _check_dose(dose, n, y_hash):
    _require(type(dose) is dict and set(dose) == set("hvfbdnr"), "dose coverage")
    metrics = {"angle_mean", "angle_min", "angle_max", "l2_mean", "rel_l2_mean", "tangent_cos_mean",
               "tangent_defined_fraction", "changed_fraction", "norm_error_max", "angle_error_max"}
    for arm, d in dose.items():
        _require(type(d) is dict and set(d) == metrics | {"changed_rows", "sha"} and _sha(d["sha"])
                 and all(type(d[k]) is float and math.isfinite(d[k]) for k in metrics),
                 f"invalid dose or output hash in {arm}")
        count = d["changed_rows"]
        _require(type(count) is int and 0 <= count <= n and d["changed_fraction"] == count / n
                 and d["l2_mean"] >= 0 and d["rel_l2_mean"] >= 0
                 and -1 <= d["tangent_cos_mean"] <= 1
                 and d["tangent_defined_fraction"] == float(arm != "n"), f"invalid changes in {arm}")
        lo, mean, hi = d["angle_min"], d["angle_mean"], d["angle_max"]
        _require(0 <= lo <= hi <= math.pi + 1.e-6 and lo - 1.e-6 <= mean <= hi + 1.e-6
                 and 0 <= d["norm_error_max"] < LIMIT and 0 <= d["angle_error_max"] < LIMIT,
                 f"BF16 angle or norm mismatch in {arm}")
        if arm == "n":
            _require(d["angle_error_max"] == hi and d["tangent_cos_mean"] == 0., "norm-only tilt")
        else:
            _require(count == n and lo > 0 and d["l2_mean"] > 0 and d["rel_l2_mean"] > 0,
                     f"zero BF16 angular dose in {arm}")
    ref = dose["r"]
    _require(ref["sha"] == y_hash and ref["tangent_cos_mean"] > .99999
             and ref["norm_error_max"] == ref["angle_error_max"] == 0., "original dose")
    for arm in "hvfbd":
        d = dose[arm]
        _require(all(abs(d[k] - ref[k]) <= d["angle_error_max"] + 1.e-6
                     for k in ("angle_min", "angle_mean", "angle_max")), f"angle summary in {arm}")


def validate(trace, cells, x_hash, y_hash):
    """CPU metadata and dose check. Compare returned sha to actual downstream U bytes.

    The checksum detects record corruption. Recomputing the mean and tensor
    values themselves requires the raw inputs, which are not stored here.
    """
    windows, _, maps = _layout(cells)
    _require(type(trace) is dict and _sha(x_hash) and _sha(y_hash), "trace or endpoint hashes")
    expected = _design(cells, windows, maps, trace.get("columns"))
    expected.update(x_sha=x_hash, y_sha=y_hash, replay=dict(add=y_hash, direction=y_hash))
    _require(set(trace) == set(expected) | {"mean_sha", "projection_error_max", "dose", "checksum"}
             and all(trace[k] == v for k, v in expected.items()) and _sha(trace["mean_sha"]),
             "trace design, replay or provenance")
    defect = trace["projection_error_max"]
    _require(type(defect) is float and 0 <= defect < 1.e-5, "projection defect")
    _check_dose(trace["dose"], len(cells), y_hash)
    _require(trace["checksum"] == _checksum({k: v for k, v in trace.items() if k != "checksum"}),
             "trace checksum")
    return {a: dict(trace["dose"][a]) for a in (*ARMS, "r")}
