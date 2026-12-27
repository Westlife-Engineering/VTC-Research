"""R69 physical typical retrieval with the single-cut G66 UEN gate."""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from control import digest
import medoid_router as base
from study import path_for


ARMS = ["r69_mad", "r69_pair"]
GATES = ["r66_typical_uen_mad", "r66_typical_uen_pair"]
RULE = dict(zip(ARMS, ("mad", "pair"), strict=True))
TRACE = ("gate_arm", "bank_signature", "fit_sha", "fits_sha", "references", "middle_rows",
         "pair_count", "merger_bytes", "middle_bytes", "resident_bytes", "statistic_bytes")


def needs(arm):
    if arm not in RULE:
        raise KeyError(arm)
    return base.TAP, ("merger",)


def classify(maps, cut):
    """Distances in tower order. Return G66-scale signals for exact equality checks."""
    if (maps.shape != (4, 576) or maps.dtype != np.float32 or not np.isfinite(maps).all()
            or maps.min() < 0 or maps.max() > 2 or not math.isfinite(cut)):
        raise ValueError("bad R69 field or cutoff")
    total = maps[0].astype(np.float64)
    for layer in maps[1:]:
        total += layer
    total.partition(-2)
    value = float(total[-1] + total[-2])
    high = value >= cut
    return ("H" if high else "L", base.bg.old.UP_BASE if high else base.bg.old.LOW_FIXED,
            dict(pool=value * 8., cut=float(cut) * 8.))


def _cut(product, arm):
    data = path_for("G66", "out/fits.json").read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    report = json.loads(data)[product.name]["typical"]
    assert report["n"] == product.n and len(bytes.fromhex(report["normal"])) == 32
    item = report["rules"]["uen"][RULE[arm]]
    assert math.isfinite(item["spread"]) and item["spread"] > 0
    assert 0 <= item["high"] <= product.n and math.isfinite(item["cut"])
    assert item["cut"] == item["median"] + base.bg.old.RISK_THRESHOLD * base.bg.old.MAD_TO_SD * item["spread"]
    cut = np.float64(item["cut"]) / 8.
    assert cut * 8. == item["cut"] and cut.nbytes == 8
    signature = digest(dict(file=sha, product=product.name, normal=report["normal"],
                            gate=GATES[ARMS.index(arm)], threshold=float(cut)))
    return cut, signature, report["normal"], sha, len(data)


def _support(product, arm):
    needs(arm)
    added = 0
    if not hasattr(product, "_r69_support"):
        desc = base._description(product)
        raw = base._compact(product, desc)
        added = sum(raw[f].nbytes for f in base.mem.FIELDS)
        # Logical component sizes only. Mapped and gathered bytes overlap.
        cold = dict(merger=raw["merger"].nbytes, mapped_middle=4 * added, gathered_middle=added,
                    local_indices=desc["storage"], normal=product.normal.nbytes,
                    dist=product.dist.nbytes, legacy_stats=sum(
                        x.nbytes for stats in product.stats.values() for pair in stats.values() for x in pair))
        product._r69_support = dict(raw=raw, signature=base.bank_signature(desc), cuts={}, cold=cold)
    state = product._r69_support
    if arm not in state["cuts"]:
        cut, signature, normal, sha, length = _cut(product, arm)
        if state["cuts"]:
            assert (normal, sha, length) == (state["normal"], state["fits_sha"], state["cold"]["fits_json"])
        else:
            state["cold"]["fits_json"] = length
            state.update(normal=normal, fits_sha=sha)
        state["cuts"][arm] = (cut, signature)
        added += cut.nbytes
    return state, added


class _Host:
    def __init__(self, product, arm):
        state, self.new_statistic_bytes = _support(product, arm)
        self.arm = arm
        self.raw = state["raw"]
        self.cut, sig = state["cuts"][arm]
        self.fields = base.bg._online_fields()
        sizes = {key: t.nbytes for key, t in self.raw.items()}
        rows = product.n * base.mem.CELLS
        self.resident_bytes = sum(sizes.values()) + self.cut.nbytes
        self.metadata = dict(gate_arm=GATES[ARMS.index(arm)], high_action=base.bg.old.UP_BASE,
                             references=product.n, tensors=sizes, tensor_bytes=sum(sizes.values()),
                             statistic_bytes=self.cut.nbytes, resident_bytes=self.resident_bytes,
                             source=product.source_sha, normal=state["normal"], cold=dict(state["cold"]),
                             fits_sha=state["fits_sha"], fit_sha=sig, bank_signature=state["signature"],
                             middle_rows=rows, pair_count=len(base.TAP) * base.mem.LENGTH * rows,
                             merger_bytes=sizes["merger"], middle_bytes=sum(sizes[f] for f in base.mem.FIELDS),
                             pinned=all(t.is_pinned() for t in self.raw.values()))

    def pick(self, p, k=192, *, inspect=False):
        if p.shape != base.FULL_GRID or k not in (72, 192):
            raise ValueError("bad R69 grid or budget")
        f = self.fields(p, self)
        maps = base._maps(f)
        branch, action, signals = classify(maps, self.cut)
        if branch == "L":
            residual = f.residual
        else:
            f._sim_parts = None
            residual = None
        gram = f.gram
        order, info = base.native.select(action, base.FULL_GRID, k, gram, maps[0], residual, trace=False)
        assert f.loaded == set(self.raw) and f.transferred == self.metadata["tensor_bytes"]
        assert (branch == "L") == ("nn" in f.saved) == (f._residual is not None)
        assert f._sim_parts is None and f._local is None
        info.update(branch=branch, signals=signals, dual=False, residual_used=branch == "L",
                    local_used=False, bank_bytes=f.transferred)
        for key in TRACE:
            info[key] = self.metadata[key]
        if inspect:
            info.update(maps_sha=base.row_signature(maps), merger_sha=base.row_signature(maps[0]),
                        gram_sha=base.row_signature(gram), cold=dict(self.metadata["cold"]))
        return order, info


def bind(shared, arm):
    host = _Host(shared, arm)
    assert host.metadata["pinned"]
    return host


def preload(name, arm, *, pin=True):
    host = _Host(base.Product(name, needs(arm)[1], pin=pin), arm)
    assert not pin or host.metadata["pinned"]
    return host


def pick(f, arm, k=192):
    needs(arm)
    if not hasattr(f.bank, "_r69_hosts"):
        f.bank._r69_hosts = {}
    hosts = f.bank._r69_hosts
    if arm not in hosts:
        hosts[arm] = _Host(f.bank, arm)
    return hosts[arm].pick(f.p, k, inspect=True)


def audit(root, frozen):
    from simple_medoid_verify import audit as check
    return check(root, frozen)
