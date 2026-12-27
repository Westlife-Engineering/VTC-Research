"""R19 physical execution of the G17, G15 and G18 two-action choices."""

from __future__ import annotations

import numpy as np
import torch

import binary_gate as bg
from frontend import FULL_GRID, P61, Product, native
import joint
from route_arms import row_signature


ARMS = ["e17_p_no_mean", "m15_p_lf_j", "c18_p_j"]
NO_MEAN, ORIGINAL = ARMS[0], "b6_p_bin"
JOINT = "j12_joint"
SPECS = {ARMS[0]: (NO_MEAN, bg.old.UP_BASE),
         ARMS[1]: (ORIGINAL, JOINT),
         ARMS[2]: (NO_MEAN, JOINT)}


def needs(arm):
    if arm not in SPECS:
        raise KeyError(arm)
    return bg.needs(ORIGINAL)


def _maxmix(maps, layers):
    """G17 operand order. Average layers, then use only the two highest cells."""
    z = bg.old.standardize(np.asarray(maps, dtype=np.float64), layers).mean(1)
    ordered = np.sort(z, axis=1)
    return 1.375 * ordered[:, -2:].mean(1) + (-0.375) * ordered[:, -1:].mean(1)


def _fit(product, gate):
    if gate == ORIGINAL:
        return bg._fit(product, "p", False), 0
    assert gate == NO_MEAN
    layers = product.stats[P61]["layers"]
    added = 0
    if not hasattr(product, "_r19_mad"):
        values = _maxmix(product.normal, layers)
        # Keep only two independent FP64 values. Both no-mean arms use them.
        product._r19_mad = tuple(x.copy() for x in bg.old.location_scale(values))
        added = sum(x.nbytes for x in product._r19_mad)
    return dict(layers=layers, mad=product._r19_mad), added


def classify(arm, maps, fit, k=192):
    gate, high_action = SPECS[arm]
    if maps.shape != (4, 576) or k not in (72, 192):
        raise ValueError("bad R19 gate input or budget")
    if gate == ORIGINAL:
        branch, _, signals = bg.classify(ORIGINAL, maps, fit, k)
    else:
        y = _maxmix(maps[None], fit["layers"])
        value = float((bg.old.standardize(y, fit["mad"]) / bg.old.MAD_TO_SD)[0])
        branch = "H" if value >= bg.old.RISK_THRESHOLD else "L"
        signals = dict(gate_value=value)
    if not all(np.isfinite(x) for x in signals.values()):
        raise ValueError("nonfinite R19 gate")
    return branch, high_action if branch == "H" else bg.old.LOW_FIXED, signals


def _execute(f, arm, fit, k, inspect):
    maps = torch.stack([f.a] + [f.layer(n) for n in needs(arm)[0]]).cpu().numpy()
    branch, action, signals = classify(arm, maps, fit, k)
    if branch == "L":
        residual = f.residual
    else:
        # Neither high action needs merger neighbor sorting or a residual Gram.
        f._sim_parts = None
        residual = None
    gram = f.gram
    if action == JOINT:
        order, _ = joint.select(maps[0], gram, k, "joint", inspect=False)
        info = dict(action=JOINT, x=None, steps=k, tracks={JOINT: k})
    else:
        order, info = native.select(action, FULL_GRID, k, gram, maps[0], residual, trace=False)
    info.update(branch=branch, gate_arm=SPECS[arm][0], signals=signals, dual=False,
                local_used=False, residual_used=branch == "L", bank_bytes=f.transferred)
    if inspect:
        info.update(maps_sha=row_signature(maps), merger_sha=row_signature(maps[0]),
                    gram_sha=row_signature(gram))
    return order, info


class _Host:
    def __init__(self, product, arm):
        self.arm = arm
        self.raw = {key: product.raw[key] for key in needs(arm)[1]}
        gate, high = SPECS[arm]
        if high == JOINT:
            joint.native()
        self.fields = bg._online_fields()
        self.fit, self.new_statistic_bytes = _fit(product, gate)
        sizes = {key: tensor.nbytes for key, tensor in self.raw.items()}
        aux = sum(x.nbytes for pair in self.fit.values() for x in pair)
        self.resident_bytes = sum(sizes.values()) + aux
        self.metadata = dict(gate_arm=gate, high_action=high, references=product.n,
                             tensors=sizes, tensor_bytes=sum(sizes.values()), statistic_bytes=aux,
                             resident_bytes=self.resident_bytes, source=product.source_sha,
                             normal=product.normal_sha, pinned=all(t.is_pinned() for t in self.raw.values()))

    def pick(self, p, k=192, *, inspect=False):
        if p.shape != FULL_GRID or k not in (72, 192):
            raise ValueError("bad R19 grid or budget")
        f = self.fields(p, self)
        order, info = _execute(f, self.arm, self.fit, k, inspect)
        assert f.loaded == set(self.raw) and f.transferred == self.metadata["tensor_bytes"]
        assert info["residual_used"] == ("nn" in f.saved) == (f._residual is not None)
        assert f._sim_parts is None and f._local is None
        return order, info


def bind(shared, arm):
    host = _Host(shared, arm)
    assert host.metadata["pinned"]
    return host


def preload(name, arm, *, pin=True):
    host = _Host(Product(name, needs(arm)[1], pin=pin), arm)
    assert not pin or host.metadata["pinned"]
    return host


def pick(f, arm, k=192):
    """Share support-only host state. Compute all four maps afresh on every call."""
    needs(arm)
    if not hasattr(f.bank, "_r19_hosts"):
        f.bank._r19_hosts = {}
    hosts = f.bank._r19_hosts
    if arm not in hosts:
        hosts[arm] = _Host(f.bank, arm)
    return hosts[arm].pick(f.p, k, inspect=True)


def audit(root, frozen):
    from live_verify import audit as check
    return check(root, frozen)
