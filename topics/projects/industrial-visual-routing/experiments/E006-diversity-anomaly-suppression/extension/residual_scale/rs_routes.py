"""P25 residual-diversity scale grid and lossless device geometry."""

import base64
import binascii
import hashlib
from itertools import product
import zlib

import numpy as np
import torch

from common6 import digest
from extension import cross_routes, design
import routes


CELLS = routes.CELLS
BUDGET = routes.BUDGET
NEIGHBORS = 10
TOP = 1024
LAMBDAS = (1/256, 1/16, 1/4, 1/2, 1, 1.5, 3, 6, 12, 16, 32, 128, 1024, 16384)
EVIDENCE_SCHEMA = "e006-p25-geometry-v1"
FULL = "fp32le-shuffle-zlib-base64"
TRIANGLE = "fp32le-lower-shuffle-zlib-base64"
GRAM_SHAPE = (CELLS, CELLS)
ARRAY_SHAPES = {"gram": GRAM_SHAPE, "residual_gram": GRAM_SHAPE, "a0": (CELLS,)}
META_FIELDS = ("device_type", "small_residual_fallback_cells", "top1024")
LOWER = np.tril_indices(CELLS)
LOWER_N = len(LOWER[0])


def _spec(lam, state):
    b, c = state
    return dict(d="res", a="base", lam=float(lam), b=b, c=c, strength=design.S[b])


_NEW = {"RS000": _spec(0, design.B0)}
for _i, (_state, _lam) in enumerate(product(design.STATES, LAMBDAS), start=1):
    _NEW[f"RS{_i:03d}"] = _spec(_lam, _state)

_OLD = {
    name: _spec(lam, (b, c))
    for (d, a, lam, b, c), name in design.CELLS.items()
    if d == "res" and a == "base" and lam in (2, 4, 8)
}
ARMS = tuple(_NEW)
ANCHORS = tuple(_OLD)
_SPECS = {**_NEW, **_OLD}


def inventory():
    """Return the JSON-ready grid in selector order within each group."""
    return dict(
        schema="e006-p25-selector-v1", geometry_schema=EVIDENCE_SCHEMA,
        cells=CELLS, budget=BUDGET, residual_neighbors=NEIGHBORS, top_neighbors=TOP,
        states=[list(state) for state in design.STATES], positive_lambdas=list(LAMBDAS),
        arms={name: spec.copy() for name, spec in _NEW.items()},
        anchors={name: spec.copy() for name, spec in _OLD.items()},
        arm_order=list(ARMS), anchor_order=list(ANCHORS),
    )


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _is_sha(value):
    return (isinstance(value, str) and len(value) == 64
            and all(digit in "0123456789abcdef" for digit in value))


def _raw_sha(values):
    return _sha(memoryview(np.ascontiguousarray(values, dtype="<f4")).cast("B"))


def _pack_array(values):
    bits = np.ascontiguousarray(values, dtype="<f4").view("<u4")
    if values.shape == GRAM_SHAPE and np.array_equal(bits, bits.T):
        kind, stored = TRIANGLE, bits[LOWER]
    else:
        kind, stored = FULL, bits
    # Group equal byte offsets to improve lossless compression of nearby FP32 values.
    shuffled = stored.view(np.uint8).reshape(-1, 4).T.tobytes()
    body = base64.b64encode(zlib.compress(shuffled, level=1)).decode("ascii")
    return dict(format=kind, sha256=_raw_sha(values), data=body)


def _unpack_array(packet, shape, label):
    if (not isinstance(packet, dict) or set(packet) != {"format", "sha256", "data"}
            or not _is_sha(packet["sha256"]) or not isinstance(packet["data"], str)):
        raise ValueError(f"{label}: invalid geometry packet")
    kind = packet["format"]
    if kind == TRIANGLE and shape == GRAM_SHAPE:
        count = LOWER_N
    elif kind == FULL:
        count = int(np.prod(shape))
    else:
        raise ValueError(f"{label}: invalid geometry encoding")
    nbytes = count * 4
    if len(packet["data"]) > 4 * ((nbytes + nbytes // 100 + 66) // 3):
        raise ValueError(f"{label}: geometry payload exceeds its encoding bound")
    try:
        payload = base64.b64decode(packet["data"], validate=True)
        stream = zlib.decompressobj()
        shuffled = stream.decompress(payload, nbytes + 1)
    except (ValueError, binascii.Error, zlib.error) as exc:
        raise ValueError(f"{label}: invalid geometry payload") from exc
    if len(shuffled) != nbytes or not stream.eof or stream.unused_data or stream.unconsumed_tail:
        raise ValueError(f"{label}: invalid geometry byte count or trailing data")
    stored = np.frombuffer(shuffled, dtype=np.uint8).reshape(4, count).T.copy().view("<u4").reshape(-1)
    if kind == TRIANGLE:
        bits = np.empty(shape, dtype="<u4")
        bits[LOWER] = stored
        bits[LOWER[::-1]] = stored
    else:
        bits = stored.reshape(shape)
    values = bits.view("<f4")
    if _raw_sha(values) != packet["sha256"] or not np.isfinite(values).all():
        raise ValueError(f"{label}: raw FP32 geometry does not match its digest or is nonfinite")
    values = np.ascontiguousarray(values, dtype=np.float32)
    values.setflags(write=False)
    return values


def _check_a0(a0):
    if np.any((a0 < 0) | (a0 > 2)):
        raise ValueError("a0 must be clamped cosine distance")


@torch.inference_mode()
def _geometry_arrays(x, bank, indices, a0):
    x = routes._feature_tensor(x, "x", CELLS, unit=True)
    if x.device.type not in ("cpu", "cuda"):
        raise ValueError("geometry requires CPU or CUDA FP32 features")
    if x.device.type == "cuda" and torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("the frozen selector requires TF32 disabled")
    if (not isinstance(bank, torch.Tensor) or bank.ndim != 2 or bank.dtype != torch.float32
            or bank.device != x.device or bank.shape[1] != x.shape[1] or len(bank) < TOP):
        raise ValueError("bank must hold FP32 unit rows on the feature device")
    if (not isinstance(indices, torch.Tensor) or indices.shape != (CELLS, TOP)
            or indices.dtype != torch.int64 or indices.device != x.device):
        raise ValueError("indices must hold the canonical int64 top 1024 rows on the feature device")
    if not isinstance(a0, torch.Tensor) or a0.dtype != torch.float32 or a0.device != x.device:
        raise ValueError("a0 must be FP32 on the feature device")
    anomaly = routes._as_float(a0, (CELLS,), "a0")
    _check_a0(anomaly)
    ids = indices.cpu().numpy()
    if ids.min() < 0 or ids.max() >= len(bank) or ids.max() > np.iinfo("<i4").max:
        raise ValueError("top1024 index outside the bank or the historical int32 digest range")
    if np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0):
        raise ValueError("repeated bank row in top1024")
    top_hash = _sha(memoryview(ids.astype("<i4", order="C")).cast("B"))
    with torch.autocast(device_type=x.device.type, enabled=False):
        gram = routes._as_float(x @ x.T, GRAM_SHAPE, "raw Gram")
    _, residual_gram, fallback = cross_routes._residual_profile(x, bank, indices, need_sim=True)
    return dict(gram=gram, residual_gram=residual_gram, a0=anomaly, device_type=x.device.type,
                small_residual_fallback_cells=fallback, top1024=top_hash)


def geometry(x, bank, indices, a0):
    """Compute device FP32 geometry and retain its exact bytes in a JSON receipt."""
    values = _geometry_arrays(x, bank, indices, a0)
    evidence = {"schema": EVIDENCE_SCHEMA, **{key: values[key] for key in META_FIELDS}}
    evidence.update({key: _pack_array(values[key]) for key in ARRAY_SHAPES})
    return {**evidence, "sha256": digest(evidence)}


def decode_geometry(evidence):
    """Verify the JSON receipt and recover native-endian FP32 arrays on the CPU."""
    expected = {"schema", "sha256", *META_FIELDS, *ARRAY_SHAPES}
    if not isinstance(evidence, dict) or set(evidence) != expected:
        raise ValueError("invalid P25 geometry fields")
    if evidence["schema"] != EVIDENCE_SCHEMA or evidence["device_type"] not in ("cpu", "cuda"):
        raise ValueError("unknown P25 geometry schema or device type")
    fallback = evidence["small_residual_fallback_cells"]
    if type(fallback) is not int or not 0 <= fallback <= CELLS or not _is_sha(evidence["top1024"]):
        raise ValueError("invalid P25 residual fallback count or top1024 digest")
    recorded = evidence["sha256"]
    if not _is_sha(recorded) or recorded != digest({k: v for k, v in evidence.items() if k != "sha256"}):
        raise ValueError("P25 geometry receipt digest mismatch")
    result = {key: _unpack_array(evidence[key], shape, key) for key, shape in ARRAY_SHAPES.items()}
    _check_a0(result["a0"])
    return {**result, **{key: evidence[key] for key in META_FIELDS}}


def verify_geometry(evidence, x, bank, indices, a0):
    """Require exact byte equality when the original tensors are recomputed on their device."""
    received = decode_geometry(evidence)
    fresh = _geometry_arrays(x, bank, indices, a0)
    for key in META_FIELDS:
        if received[key] != fresh[key]:
            raise ValueError(f"P25 same-device replay differs in {key}")
    for key in ARRAY_SHAPES:
        if evidence[key]["sha256"] != _raw_sha(fresh[key]):
            raise ValueError(f"P25 same-device replay differs in {key}")
    return received


def choose(evidence):
    """Select all routed arms and historical witnesses using the crossed kernel."""
    values = decode_geometry(evidence)
    gram = values["gram"]
    residual_gram = values["residual_gram"]
    anomaly = values["a0"]
    distance = np.float32(1) - gram
    residual_distance = np.float32(1) - residual_gram
    schedules = {b: cross_routes._beta_schedule(b, design.S[b]) for b, _ in design.STATES}
    orders, diagnostics = {}, {}
    for name, spec in _SPECS.items():
        order, trace = cross_routes._trajectory(
            gram, distance, anomaly, anomaly, lam=spec["lam"], beta=schedules[spec["b"]], c=spec["c"],
            residual_distance=residual_distance, residual_sim=residual_gram,
        )
        trace["a_fallback"] = 0
        trace["small_residual_fallback_cells"] = values["small_residual_fallback_cells"]
        orders[name], diagnostics[name] = order, trace
    return orders, diagnostics
