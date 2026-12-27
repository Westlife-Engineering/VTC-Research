"""R40. Live G34/G35 three-way routing with one trajectory per image."""

from __future__ import annotations

import numpy as np

from frontend import FULL_GRID, Product, native
import binary_gate as bg
import joint
from route_arms import row_signature


ARMS = ["r34_p_111", "r35_j_local", "r35_j_plain"]
GATE = "b6_p_l"
JOINT, PLAIN = "j12_joint", "plain_4"
SPECS = {ARMS[0]: (bg.old.UP_BASE, bg.old.SIDE),
         ARMS[1]: (JOINT, bg.old.SIDE),
         ARMS[2]: (JOINT, PLAIN)}


def needs(arm):
    _, diffuse = SPECS[arm]
    taps, keys = bg.needs(GATE)
    if diffuse == PLAIN:
        keys = tuple(key for key in keys if key != "window3")
    return taps, keys


def classify(arm, maps, fit, k=192):
    high, diffuse = SPECS[arm]
    # b6_p_l retains P61 CP31 on the non-low branch and bypasses MS0297.
    branch, _, signals = bg.classify(GATE, maps, fit, k)
    action = {"L": bg.old.LOW_FIXED, "U": high, "B": diffuse}[branch]
    if not all(np.isfinite(v) for v in signals.values()):
        raise ValueError("nonfinite R40 gate")
    return branch, action, signals


def _execute(f, arm, fit, k, inspect):
    maps = f.maps
    branch, action, signals = classify(arm, maps, fit, k)
    local = action == bg.old.SIDE
    if branch == "L":
        residual = f.residual
    else:
        f._sim_parts = None
        residual = None
    a = f.local if local else maps[0]
    gram = f.gram
    # Both B variants run the same lambda=4, schedule-off kernel. G35 labels
    # the one receiving raw A separately from the window-adjusted action.
    selector = bg.old.SIDE if action == PLAIN else action
    if selector == JOINT:
        order, _ = joint.select(a, gram, k, "joint")
        info = dict(action=action, x=None, steps=k, tracks={action: k})
    else:
        order, info = native.select(selector, FULL_GRID, k, gram, a, residual, trace=False)
        assert info["action"] == selector and info["tracks"] == {selector: k}
        if action == PLAIN:
            info.update(action=PLAIN, tracks={PLAIN: k})
    info.update(branch=branch, gate_arm=GATE, selector_action=selector, signals=signals,
                dual=False, local_used=local, residual_used=branch == "L", bank_bytes=f.transferred)
    if inspect:
        info.update(maps_sha=row_signature(maps), gram_sha=row_signature(gram),
                    merger_sha=row_signature(maps[0]), anomaly_sha=row_signature(a))
    return order, info


class _Host:
    def __init__(self, product, arm):
        self.arm = arm
        taps, keys = needs(arm)
        self.raw = {key: product.raw[key] for key in keys}
        self.fields = bg._online_fields()
        high, diffuse = SPECS[arm]
        if high == JOINT:
            joint.native()
        self.fit = bg._fit(product, "p", False)
        assert set(self.fit) == {"layers", "PKB0131"}
        aux = sum(x.nbytes for pair in self.fit.values() for x in pair)
        assert aux == 80
        # The common Product already accounts for both arrays and all raw tensors.
        self.new_statistic_bytes = 0
        sizes = {key: value.nbytes for key, value in self.raw.items()}
        self.resident_bytes = sum(sizes.values()) + aux
        self.metadata = dict(gate_arm=GATE, high_action=high, diffuse_action=diffuse,
                             references=product.n, source=product.source_sha, normal=product.normal_sha,
                             pinned=all(t.is_pinned() for t in self.raw.values()),
                             tensors=sizes, tensor_bytes=sum(sizes.values()), statistic_bytes=aux,
                             resident_bytes=self.resident_bytes, merger_bytes=sizes["merger"],
                             middle_bytes=sum(sizes[f"layer{t}"] for t in taps),
                             window_resident_bytes=sizes.get("window3", 0))

    def pick(self, p, k=192, *, inspect=False):
        if p.shape != FULL_GRID or k not in (72, 192):
            raise ValueError("bad R40 grid or budget")
        f = self.fields(p, self)
        order, info = _execute(f, self.arm, self.fit, k, inspect)
        local = info["local_used"]
        assert local == ("window3" in f.loaded) == (f._local is not None)
        assert info["residual_used"] == ("nn" in f.saved) == (f._residual is not None)
        assert f._sim_parts is None
        assert f.loaded == (set(self.raw) if local else set(self.raw) - {"window3"})
        for field in ("references", "merger_bytes", "middle_bytes", "window_resident_bytes",
                      "statistic_bytes", "resident_bytes"):
            info[field] = self.metadata[field]
        info["window_bytes"] = info["window_resident_bytes"] if local else 0
        assert (info["bank_bytes"] == info["merger_bytes"] + info["middle_bytes"] + info["window_bytes"]
                == sum(self.raw[key].nbytes for key in f.loaded))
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
    """Share only host support. Never reuse response maps or another arm's lookup."""
    needs(arm)
    if not hasattr(f.bank, "_r40_hosts"):
        f.bank._r40_hosts = {}
    hosts = f.bank._r40_hosts
    if arm not in hosts:
        hosts[arm] = _Host(f.bank, arm)
    return hosts[arm].pick(f.p, k, inspect=True)


def audit(root, frozen):
    from fork_verify import audit as check
    return check(root, frozen)
