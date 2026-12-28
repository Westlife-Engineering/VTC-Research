"""Small-support R69. The caller supplies disjoint training normals for calibration."""
from __future__ import annotations

from functools import cache, cached_property
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch

EXPERIMENT = Path(os.environ.get("LT_EXP", Path(__file__).resolve().parents[1])).resolve()
PROJECTS = EXPERIMENT.parents[2]
E001 = PROJECTS / "efficient-industrial-vtc/experiments/E001-lightweight-routing"
E003 = PROJECTS / "fourier-anomaly-detection/experiments/E003-recursive-routing"
E006 = PROJECTS / "industrial-visual-routing/experiments/E006-diversity-anomaly-suppression"
E007 = PROJECTS / "industrial-visual-routing/experiments/E007-native-resolution-routing"
# Verify live dependencies even when running the lightweight code from a frozen snapshot.
PINNED = {
    E001 / "bank/__init__.py": "5dad78b5aecd1ada65654d43851aa145f931c5afa129da319d5c4331175ddabd",
    E001 / "bank/assets.py": "41256e85e1e2b3979efd642eb61cc5f5912ff27440ac5695615dc0a0ac1d3afa",
    E001 / "bank/native.py": "10679b0325ab3be314f8ecedcff75cd4e5c26dc9ef45426fe23886daafdde088",
    E001 / "bank/router.py": "626d6661a86763eff1413f8770d79be32e1c708a17556694f21d23cb30f2f9fb",
    E001 / "bank/policy.py": "f54dd69106673bb0e56a2eb36c9949be352d94b9de38be3be020ec25dbbe6ebf",
    E001 / "bank/trajectory.cpp": "7dfbcf331f3e35aaf24ca8f0f9509824e0a803052971aeb81fb0e0807edb948a",
    E003 / "row_subset.py": "1ba3294f4019cbea8ae289d6c6e25fc9b5a3f75fbcbff838b9996977588d8f11",
    E006 / "extension/cross_routes.cpp": "8503fa64c193537f9be69fcfa488fc4a2805906de5d3639d8e82e6b51cf5c583",
    E007 / "e007/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    E007 / "e007/common.py": "13a4abfde74e0eefd2b64a55deb0385c19255474a8e89ae4ea42808ba6e98022",
    E007 / "e007/features.py": "b7d180f5cf9805d4affa8640700823d399a19cd07e48c901c74fcd28941ff290",
    E007 / "e007/select.py": "eb88b94f215cc2a66b79d8af10062ce7fedc140eb70dfd35277e5cf79a1c3efe",
}
TAPS = (8, 16, 24)
ARMS = ("lf", "ub", "r69-1s", "r69-2s")


@cache
def _upstream():
    """Reuse E001's selector and E003's medoid, without loading any historical bank."""
    for path, expected in PINNED.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"R69 dependency changed: {path}")
    paths = sys.path[:]
    try:
        sys.path[:0] = [str(E001), str(E003), str(E007)]
        native = importlib.import_module("bank.native")
        router = importlib.import_module("bank.router")
        subset = importlib.import_module("row_subset")
    finally:
        sys.path[:] = paths
    for module, path in ((native, E001/"bank/native.py"), (router, E001/"bank/router.py"),
                         (subset, E003/"row_subset.py")):
        if Path(module.__file__).resolve() != path:
            raise RuntimeError(f"unexpected routing dependency {module.__file__}")
    for module in ("bank", "bank.assets", "bank.policy", "e007", "e007.common", "e007.select", "e007.features"):
        if Path(sys.modules[module].__file__).resolve() not in PINNED:
            raise RuntimeError(f"unexpected routing dependency {module}")
    # Only the compiled kernel belongs in this run's build cache.
    root = os.environ.get("LT_ROOT", Path.home()/"vtc-runs/lightweight-training/E001-routing-adaptation")
    native.RUN_ROOT = Path(root) / "compiled" / "r69"
    return native, router, subset


def _digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _median(pairs):
    # Exact integer masses. At an even split, take the midpoint as in np.median.
    ordered = sorted(pairs)
    total = sum(w for _, w in ordered)
    cumulative = 0
    for i, (value, weight) in enumerate(ordered):
        cumulative += weight
        if 2 * cumulative == total:
            return (value + ordered[i+1][0]) / 2
        if 2 * cumulative > total:
            return value
    raise ValueError("empty calibration")


def fit_gate(by_product, shot, hw):
    """Fit a single product-balanced cutoff. Provide raw F scores grouped by product."""
    if shot not in (1, 2) or len(hw) != 2 or min(hw) <= 0 or hw[0]*hw[1] < 2:
        raise ValueError("invalid calibration scope")
    scores = {p: sorted(map(float, values)) for p, values in by_product.items()}
    if not scores or not all(isinstance(p, str) and p and values for p, values in scores.items()):
        raise ValueError("expected nonempty product -> scores mapping")
    if any(not 0 <= f <= 16 for values in scores.values() for f in values):
        raise ValueError("invalid R69 score")
    counts = {p: len(values) for p, values in scores.items()}
    unit = math.lcm(*counts.values())
    pairs = [(f, unit//len(values)) for values in scores.values() for f in values]
    median = _median(pairs)
    mad = _median([(abs(f - median), w) for f, w in pairs])
    cut = median + 1.255 * 1.4826 * mad if mad > 0 else None
    fit = dict(version=1, shot=shot, hw=list(hw), counts=counts, median=median, mad=mad,
               cut=cut, scores_sha256=_digest(scores))
    return {**fit, "sha256": _digest(fit)}


class _Fields:
    """Compute only the fields consumed by a route. Supports stay in caller order."""

    def __init__(self, routes):
        self.q, self.refs, self.hw = routes.q, routes.refs, routes.hw
        self.n = routes.n
        if len(self.refs) not in (1, 2) or self.n < 2:
            raise ValueError("expected one or two supports and at least two cells")
        if routes.z.is_cuda and torch.backends.cuda.matmul.allow_tf32:
            raise ValueError("R69 requires FP32 matmul without TF32")
        self.native, self.router, self.subset = _upstream()
        self.query = self.router.normalize(routes.z)
        self.bank = self.router.unit_rows(torch.cat([r["z"] for r in self.refs]))
        self.a, self.parts = self.router._similarities(self.query, self.bank)

    @cached_property
    def gram(self):
        return (self.query @ self.query.T).cpu().numpy()

    @cached_property
    def residual(self):
        if len(self.bank) < 10:
            raise ValueError("LF requires at least ten support tokens")
        pos = self.router._nearest(self.parts)
        return self.router._residual_gram(self.query, self.bank, pos).cpu().numpy()

    def _patches(self, item, tap):
        x = item.get(f"h{tap}")
        if x is None or x.ndim != 3 or x.shape[:2] != (self.n, 4) or x.device != self.query.device:
            raise ValueError(f"R69 needs aligned h{tap}[N,4,C] for all images")
        return x

    def _layer(self, tap):
        patches = self._patches(self.q, tap).flatten(0, 1)
        ids = torch.arange(self.n, device=patches.device)
        reps = []
        for ref in self.refs:
            x = self._patches(ref, tap)
            pos = self.subset._choose(x, self.n, "typical")
            reps.append(x[ids, pos])
        bank = torch.cat(reps)
        # E007 patch_scores expects a normalized bank for FP32 input.
        if bank.dtype == torch.float32:
            bank = self.router.normalize(bank)
        return self.router.patch_scores(patches, bank, self.n)[0]

    @cached_property
    def maps(self):
        return torch.stack([self.a] + [self._layer(t) for t in TAPS]).cpu().numpy()

    @cached_property
    def score(self):
        maps = self.maps
        if not (np.isfinite(maps).all() and maps.min() >= 0 and maps.max() <= 2):
            raise ValueError("invalid R69 maps")
        total = maps[0].astype(np.float64)
        for layer in maps[1:]:
            total += layer
        total.partition(-2)
        return float(total[-1] + total[-2])

    def order(self, branch, k):
        low = branch == "lf"
        action = self.native.LOW_FIXED if low else self.native.UP_BASE
        residual = self.residual if low else None
        anomaly = self.a.cpu().numpy()
        for field in (anomaly, self.gram, residual):
            if field is not None and not np.isfinite(field).all():
                raise ValueError("nonfinite selector field")
        order, _ = self.native.select(action, self.hw, k, self.gram, anomaly, residual)
        return order.tolist()


def _fields(routes):
    if not hasattr(routes, "_r69"):
        routes._r69 = _Fields(routes)
    return routes._r69


@torch.no_grad()
def gate_score(routes):
    """Unscaled F for calibration. Caller owns identities and sample isolation."""
    with torch.autocast(device_type=routes.z.device.type, enabled=False):
        return _fields(routes).score


def _verified_cut(gate, shot, hw):
    if not gate or gate.get("version") != 1 or gate.get("shot") != shot or gate.get("hw") != list(hw):
        raise ValueError("R69 requires a gate fitted at this shot and resolution")
    if gate.get("sha256") != _digest({k: v for k, v in gate.items() if k != "sha256"}):
        raise ValueError("R69 gate hash mismatch")
    if gate["cut"] is None or not math.isfinite(gate["cut"]) or gate["mad"] <= 0:
        raise ValueError("degenerate MAD, report LF and UB separately")
    return gate["cut"]


def select(routes, name, k):
    """Use from Routes.route with no grad or autocast."""
    if name not in ARMS or not 1 <= k <= routes.n:
        raise ValueError("unknown R69 route or invalid budget")
    shot = len(routes.refs)
    meta = {"shot": shot}
    branch = name
    if name.startswith("r69-"):
        if name != f"r69-{shot}s":
            raise ValueError("R69 support count mismatch")
        gate = getattr(routes, "gate", None)
        cut = _verified_cut(gate, shot, routes.hw)
        score = gate_score(routes)
        branch = "ub" if score >= cut else "lf"
        meta.update(F=score, cut=cut, gate_sha256=gate["sha256"])
    meta["branch"] = branch
    return _fields(routes).order(branch, k), meta
