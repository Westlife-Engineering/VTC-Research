"""R14 physical merger subbanks for two fixed actions. No gate or fitted statistics."""

from __future__ import annotations

import base64
from types import SimpleNamespace

import numpy as np

from control import digest
from frontend import Fields
import reduced
from refs import plan
from route_arms import LOW_FIXED, UP_BASE, pick as route, row_signature


SPECS = {f"a14_r{cap}_{side}": (cap, action)
         for cap in (8, 16, 32) for side, action in (("l", LOW_FIXED), ("h", UP_BASE))}
ARMS = [arm for arm, (cap, _) in SPECS.items() if cap != 32]
CHECKS = [arm for arm, (cap, _) in SPECS.items() if cap == 32]


def config():
    return reduced.config()


def needs(arm):
    if arm not in SPECS:
        raise KeyError(arm)
    return (), ()


def project(meta):
    """Project an R03 ag host receipt onto the deployed merger tensor alone."""
    if meta["base"] != "ag":
        raise ValueError("expected R03 ag metadata")
    data = {k: meta[k] for k in ("product", "original_n", "indices", "merger_sha",
                                 "selected_ids_sha", "pinned", "tensor_bytes")}
    return dict(data, resident_bytes=meta["tensor_bytes"], statistic_bytes=0)


def decode_a(info):
    """Decode the exact 576 little-endian FP32 distances from a quality L row."""
    if info["action"] != LOW_FIXED:
        raise ValueError("only the L action stores merger distances")
    payload = base64.b64decode(info["a_b64"], validate=True)
    a = np.frombuffer(payload, dtype="<f4")
    if (a.shape != (576,) or not (a.min() >= 0 and a.max() <= 2)
            or row_signature(a) != info["maps_sha"]):
        raise ValueError("invalid merger distances or signature")
    return a


class _Builder:
    @classmethod
    def open(cls, name, pin):
        return cls(reduced._Builder.open(name, pin))

    def __init__(self, source):
        self.source = source
        self.order = plan(source.pairs, source.ids, "random", seed=42).tolist()
        assert self.order == source.plan["methods"]["random"]["order"]
        self.hosts = {}

    def host(self, arm):
        cap, action = SPECS[arm]
        ids = tuple(sorted(self.order[:cap]))
        key = (ids, action)
        if key not in self.hosts:
            # _read checks every selected image's BF16 rows against R00. No ag
            # risk table, fitted window or other gate state is needed here.
            source = self.source
            rows, signature = source._read(ids)
            meta = dict(product=source.record["product"], original_n=len(source.ids),
                        indices=list(ids), merger_sha=signature,
                        selected_ids_sha=digest([source.ids[i] for i in ids]),
                        pinned=rows.is_pinned(), tensor_bytes=rows.nbytes,
                        resident_bytes=rows.nbytes, statistic_bytes=0)
            self.hosts[key] = _Host(rows, action, meta)
        return self.hosts[key]


class _Host:
    def __init__(self, rows, action, metadata):
        self.action = action
        self.raw = {"merger": rows}
        self.metadata = metadata
        self.signature = digest(metadata)
        self.resident_bytes = rows.nbytes

    def pick(self, p, k=192):
        """One fresh physical search per online request, without replay diagnostics."""
        return self._run(p, k, None)

    def _run(self, p, k, searches):
        hit = searches is not None and self.action == UP_BASE and self.signature in searches
        if hit:
            a, gram = searches[self.signature]
            f = SimpleNamespace(p=p, a=a, gram=gram, transferred=0)
        else:
            f = Fields(p, self)
        order, info = route(f, self.action, k)
        info.update(search_n=len(self.metadata["indices"]), bank_signature=self.signature,
                    bank_bytes=f.transferred, search_reused=hit)
        if searches is not None:
            # Retain no GPU references, distance blocks, residuals or neighbors.
            a = f.a.cpu()
            searches[self.signature] = a, f.gram
            x = np.asarray(a.numpy(), dtype="<f4")
            assert x.shape == (576,) and x.min() >= 0 and x.max() <= 2
            info["maps_sha"] = row_signature(x)
            if self.action == LOW_FIXED:
                info["a_b64"] = base64.b64encode(x.tobytes()).decode("ascii")
        return order, info


def preload(name, arm, *, pin=True):
    """Online.preload extension. Return only the verified, compact CPU merger rows."""
    needs(arm)
    return _Builder.open(name, pin).host(arm)


def pick(f, arm, k=192):
    """Worker extension. Neither the parent's full-bank maps nor its neighbors enter."""
    needs(arm)
    if not hasattr(f.bank, "_compact_builder"):
        f.bank._compact_builder = _Builder.open(f.bank.name, f.bank.pinned)
    host = f.bank._compact_builder.host(arm)
    if not hasattr(f, "_compact_cache"):
        f._compact_cache = {}, {}
    searches, routes = f._compact_cache
    key = (host.signature, host.action, k)
    if key in routes:
        order, info = routes[key]
        return order, dict(info, route_reused=True, search_reused=True, bank_bytes=0)
    order, info = host._run(f.p, k, searches)
    info["route_reused"] = False
    routes[key] = order, info.copy()
    return order, info

def audit(root, frozen):
    from compact_verify import audit as verify
    return verify(root, frozen)
