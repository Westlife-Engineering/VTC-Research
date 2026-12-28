"""P61-1s for Real-IAD 448. Offline CPU calibration, online single-reference routing."""
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json

import numpy as np
import torch

from .data import load_rows
from .host import freeze_key
from .locks import ROOT
from .r69_fit import TRAIN, TRAIN_SHA, _normals
from .routes import Routes
from .routes_r69 import TAPS, _Fields, _digest, _upstream

HW = (16, 16)
N = 256
SCHEMA = "p61-1s-train-normal-v1"


class _FullFields(_Fields):
    """Reuse the merger, neighbors and Gram paths. P61 keeps all four support patches."""

    def __init__(self, routes):
        if routes.hw != HW or len(routes.refs) != 1:
            raise ValueError("P61-1s requires one 448 support")
        for item in (routes.q, routes.refs[0]):
            for key, shape in (("z", (N, 3584)), *((f"h{t}", (N, 4, 1280)) for t in TAPS)):
                x = item.get(key)
                if (x is None or x.shape != shape or x.dtype != torch.bfloat16
                        or x.device != routes.z.device):
                    raise ValueError(f"invalid P61-1s {key}")
        super().__init__(routes)

    def _layer(self, tap):
        query = self._patches(self.q, tap).flatten(0, 1)
        support = self._patches(self.refs[0], tap).flatten(0, 1)
        return self.router.patch_scores(query, support, self.n)[0]


def _cached(view, sha, receipts):
    key = freeze_key(448, view, sha, TAPS)
    ident = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    payload = (ROOT / "cache/vision-448" / (ident + ".pt")).read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if receipts.setdefault(ident, digest) != digest:
        raise ValueError("cache changed during calibration")
    row = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    if row["id"] != ident or row["key"] != key or row["data"]["hw"] != HW:
        raise ValueError("P61-1s cache identity mismatch")
    return row["data"]


def _calibrate(maps, receipts):
    _upstream()
    from bank.policy import fit as fit_stats
    from e007.features import local_stats
    if (maps.shape != (192, 4, N) or maps.dtype != np.float32
            or not np.isfinite(maps).all() or maps.min() < 0 or maps.max() > 2):
        raise ValueError("invalid training distance maps")
    stats = fit_stats(maps)
    window = local_stats(torch.from_numpy(maps[:, 0]), side=3, shape=HW)
    record = dict(schema=SCHEMA, shot=1, hw=list(HW), taps=list(TAPS), normals=len(maps),
                  manifest_sha256=TRAIN_SHA, cache_count=len(receipts), caches_sha256=_digest(receipts),
                  maps_sha256=hashlib.sha256(maps.tobytes()).hexdigest(),
                  stats={key: [a.tolist() for a in pair] for key, pair in stats.items()},
                  window3=window.tolist())
    return {**record, "sha256": _digest(record)}


@torch.inference_mode()
def fit():
    """Return a JSON-serializable fit. No cache filling, model load, GPU or output writes."""
    entries = _normals(load_rows(TRAIN), {"panels": ["route"]})
    receipts, maps = {}, []
    for _, r in entries:
        q = _cached(r["view_id"], r["image_sha256"], receipts)
        ref = _cached(r["support_view_ids"][0], r["support_sha256s"][0], receipts)
        maps.append(_FullFields(Routes(q, [ref])).maps)
    if len(receipts) != 295:
        raise ValueError("expected 192 queries and 103 unique supports")
    return _calibrate(np.stack(maps), receipts)


@dataclass(frozen=True)
class _Prepared:
    stats: dict
    window: np.ndarray
    sha256: str


def prepare(fit_dict):
    """Validate and deserialize once, before warm-up or measurement."""
    expected = dict(schema=SCHEMA, shot=1, hw=list(HW), taps=list(TAPS), normals=192,
                    manifest_sha256=TRAIN_SHA, cache_count=295)
    if (any(fit_dict.get(key) != value for key, value in expected.items())
            or fit_dict.get("sha256") != _digest({k: v for k, v in fit_dict.items() if k != "sha256"})):
        raise ValueError("invalid P61-1s calibration scope or digest")
    stats = {}
    for key, shape in (("layers", (1, 4, 1)), ("PKB0131", (1,)), ("MS0297", (1,))):
        pair = np.asarray(fit_dict["stats"][key], dtype=np.float64)
        if pair.shape != (2, *shape) or not np.isfinite(pair).all() or np.any(pair[1] <= 0):
            raise ValueError(f"invalid P61-1s statistic {key}")
        pair.setflags(write=False)
        stats[key] = tuple(pair)
    window = np.asarray(fit_dict["window3"], dtype=np.float32)
    if window.shape != (2, N) or not np.isfinite(window).all() or np.any(window[1] < 0):
        raise ValueError("invalid P61-1s local statistics")
    window.setflags(write=False)
    return _Prepared(stats, window, fit_dict["sha256"])


@torch.no_grad()
def select(routes, k, fit_dict):
    """Return priority order and branch evidence. Caller restores raster order and M-RoPE."""
    if type(k) is not int or not 2 <= k <= N:
        raise ValueError("invalid P61-1s budget")
    gate = fit_dict if isinstance(fit_dict, _Prepared) else prepare(fit_dict)
    with torch.autocast(device_type=routes.z.device.type, enabled=False):
        f = _FullFields(routes)
        maps = f.maps
        branch, action, signals = f.router.policy(maps, gate.stats, k)
        residual = None
        anomaly = maps[0]
        if action == f.native.SIDE:
            # Already on the CPU for the policy. Keep the 2x256 statistics there too.
            local = (anomaly - gate.window[0]) / gate.window[1].clip(min=1e-6)
            anomaly, _ = f.router.rank_scale(local, np.sort(anomaly, kind="stable"), anomaly)
        elif action != f.native.UP_BASE:
            # Includes the deferred U prefix comparison, even if UP_BASE wins.
            residual = f.residual
        if not all(np.isfinite(x).all() for x in (maps, f.gram, residual) if x is not None):
            raise ValueError("nonfinite P61-1s fields")
        order, info = f.native.select(action, HW, k, f.gram, anomaly, residual)
    return order.tolist(), dict(shot=1, branch=branch, signals=signals, gate_sha256=gate.sha256,
                                **info)
