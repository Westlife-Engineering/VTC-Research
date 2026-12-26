"""Anonymous E001 block-16 grids only. CPU quality packets for E002 §2.6."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
import re
import time
import zlib

import numpy as np
import torch
from fad.geometry import geometry, restore

from signalops.provenance import ARMS, ROOT, canonical, digest, elapsed, read, sha, t0, write
from signalops.windows import AREAS, from_counts, grid as window_grid
from .operators import SPECS, transform


def _hex(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _validate(req):
    fields = {"protocol", "op", "methods", "arm", "native", "size", "reference", "support", "queries"}
    if not isinstance(req, dict) or set(req) != fields:
        raise ValueError("expected only anonymous request fields")
    arm = req["arm"]
    if arm not in tuple(ARMS) or req["op"] != "Raw" or req["methods"] != list(SPECS):
        raise ValueError("invalid arm or method set")
    for field in ("native", "size"):
        pair = req[field]
        if not isinstance(pair, list) or len(pair) != 2 or any(type(v) is not int or v < 1 for v in pair):
            raise ValueError("expected [width, height] of positive integers")
    w, h = req["native"]
    if w*h >= 2**31:
        raise ValueError("native raster exceeds int32 integral range")
    meta = geometry(w, h, arm)
    if tuple(req["size"][::-1]) != meta.grid_shape(14):
        raise ValueError("expected full block-16 canvas grid")
    seen = set()
    for group in ("reference", "support", "queries"):
        entries = req[group]
        if not isinstance(entries, list) or (group == "reference" and len(entries) != 1):
            raise ValueError("invalid anonymous group")
        expected = {"uid"} if group == "reference" else {"uid", "effective"}
        for key in entries:
            if not isinstance(key, dict) or set(key) != expected or not all(map(_hex, key.values())):
                raise ValueError("expected anonymous identities and fingerprints only")
            if key["uid"] in seen:
                raise ValueError("duplicate identity across anonymous groups")
            seen.add(key["uid"])
    return meta


def _array_hash(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast("B")).hexdigest()


def _forward(key, meta, valid):
    # Load the same bytes we verified. The reference UID is provenance only.
    path = ROOT / "grids" / meta.arm / (key["uid"] + ".npy")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != key["effective"]:
        raise ValueError("grid file fingerprint changed")
    source = np.load(io.BytesIO(payload), allow_pickle=False)
    if (not isinstance(source, np.ndarray) or source.dtype != np.float32 or source.shape != valid.shape
            or not np.isfinite(source).all() or source.min() < 0 or source.max() > 2):
        raise ValueError("invalid archived block-16 grid")
    before = time.perf_counter_ns()
    maps, diagnostics = transform(source, valid)
    solver_ms = (time.perf_counter_ns() - before) * 1e-6
    scores = {}
    k = (int(valid.sum()) + 999) // 1000
    for name, array in maps.items():
        values = array[valid]
        values.partition(-k)
        scores[name] = float(values[-k:].mean(dtype=np.float32))
    return maps, scores, dict(diagnostics=diagnostics, solver_ms=solver_ms)


def _select(native, uid):
    """One hotspot threshold and two sequential int32 integrals for all three areas."""
    h, w = native.shape
    hot = AREAS[0][1]
    if any(fraction != hot for _, fraction in AREAS):
        raise ValueError("shared threshold requires equal hotspot fractions")
    k = (w*h*hot + 999) // 1000
    threshold = np.partition(native.ravel(), -k)[-k]
    candidates = [window_grid(w, h, area) for area, _ in AREAS]
    counts = [np.empty((len(x), 2), dtype="<i4") for x, _, _, _ in candidates]
    integral = np.zeros((h+1, w+1), dtype=np.int32)
    totals = []
    for column, comparison in enumerate((np.greater, np.equal)):
        comparison(native, threshold, out=integral[1:, 1:])
        np.cumsum(integral, axis=1, dtype=np.int32, out=integral)
        np.cumsum(integral, axis=0, dtype=np.int32, out=integral)
        totals.append(int(integral[-1, -1]))
        for (x, y, s, _), pair in zip(candidates, counts):
            pair[:, column] = (integral[y+s, x+s] - integral[y, x+s]
                               - integral[y+s, x] + integral[y, x])
    above, ties = totals
    empty = ties == w*h
    windows = [
        [area, hot, *from_counts(uid, w, h, area, hot, above, ties, pair)]
        for (area, _), pair in zip(AREAS, counts)
    ]
    header = np.array([above, ties, int(empty), 0], dtype="<i4")
    packed = np.concatenate([header, *(pair.ravel() for pair in counts)])
    return dict(windows=windows, empty=empty), packed


def _query(directory, key, meta, maps, scores, info, coords):
    uid = key["uid"]
    out = {}
    info["native_hashes"] = {}
    for name, array in maps.items():
        native = restore(array, meta)
        np.clip(native, 0, 2, out=native)
        info["native_hashes"][name] = _array_hash(native)
        rec, packed = _select(native, uid)
        blob = zlib.compress(memoryview(packed).cast("B"), level=1)
        rec.update(integrals=[coords.tell(), len(blob)], score=scores[name], map_sha256=_array_hash(array))
        coords.write(blob)
        out[name] = rec
        del native
    with (directory / (uid + ".npz")).open("xb") as bundle:
        np.savez(bundle, **maps)
    return out


def quality(directory: Path) -> dict:
    """Seal anonymous predictions. Calibration and any label joins belong to the caller."""
    clock = t0()
    if (directory / "seal.json").exists():
        raise FileExistsError("packet already sealed")
    request = directory / "request.json"
    request_sha = sha(request)
    req = read(request)
    meta = _validate(req)
    valid = meta.valid_fractions(14) > 0
    torch.set_num_threads(1)
    names = ["request.json", "pred.jsonl", "grid.z"]
    with (directory / "pred.jsonl").open("xb") as records, (directory / "grid.z").open("xb") as coords:
        for group in ("support", "queries"):
            for key in req[group]:
                maps, scores, info = _forward(key, meta, valid)
                row = dict(**key, meta=info, failed=False)
                if group == "support":
                    row["scores"] = scores
                else:
                    row["methods"] = _query(directory, key, meta, maps, scores, info, coords)
                    names.append(key["uid"] + ".npz")
                records.write(canonical(row) + b"\n")
                del maps
    files = {name: sha(directory / name) for name in names}
    if files["request.json"] != request_sha:
        raise ValueError("request changed during processing")
    reference = dict(uids=[req["reference"][0]["uid"]], archived=True, ms=0, model_bytes=0,
                     resident_delta=0, precompute_peak=0, host_rgb=0)
    seal = dict(request=digest(req), reference=reference, methods=req["methods"],
                queries=len(req["queries"]), support=len(req["support"]), files=files,
                device="cpu", peak=0, reserved=0, time=elapsed(clock))
    write(directory / "seal.json", seal)
    return seal
