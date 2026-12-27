"""E003 D01 nested support banks. Never consult a full-bank query or neighbor cache."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from types import SimpleNamespace

import numpy as np
import torch
from safetensors import safe_open

from control import R, digest, get, sha
from frontend import DIM, FULL_GRID, MERGER, MODEL_REVISION, Fields, fit
from e007.features import local_stats
from refs import subset
from route_arms import pick as route, row_signature
from runio import sha_tensor


# Pin the receipts and the accepted study rather than using the newest file in runs/.
_D01 = "f0027fa9855145f7aaaa4f4bd26875209b9740d71ad190bc923d246e287d6880"
_STUDY = "98b1211a22cfc97637c386b528941ce05741e4878682ef7f1aae6c62de709cc3"
_CPU = "4e829a42028e8796d5680ca4d7721b760adefbe2efca92cc6216efb4ba296049"


@dataclass(frozen=True)
class Spec:
    base: str
    method: str
    search: int
    risk: int


def _specs():
    yield "ag_32", Spec("ag", "cover", 32, 32)
    yield "merger_32", Spec(MERGER, "cover", 32, 32)
    for method in ("random", "cover"):
        for n in (4, 8, 16):
            yield f"ag_{method}_{n}", Spec("ag", method, n, n)
            yield f"merger_{method}_{n}", Spec(MERGER, method, n, n)
            yield f"ag_{method}_{n}_32", Spec("ag", method, n, 32)
            yield f"ag_{method}_32_{n}", Spec("ag", method, 32, n)


SPECS = dict(_specs())


def arms(cross=True):
    return [arm for arm, s in SPECS.items() if cross or s.search == s.risk]


def needs(arm):
    if arm not in SPECS:
        raise KeyError(arm)
    # The extension reads only selected merger slices. No full-size fields needed.
    return (), ()


@cache
def _sources():
    entry = get(R / "analyses/D01.json")
    root = R / "runs" / entry["run_id"]
    assert entry["status"] == "passed" and entry["receipt"] == sha(root / "receipt.json") == _D01
    assert sha(root / "study.json") == _STUDY
    receipt, study = get(root / "receipt.json"), get(root / "study.json")
    assert receipt["status"] == "passed" and receipt["config_hash"] == study["config_hash"]
    assert study["config"]["samples"] == ["support"] and study["config"]["seed"] == 42
    orders = root / "out/orders.json"
    assert sha(orders) == receipt["outputs"]["out/orders.json"]["sha256"]

    parent = R / "runs" / get(R / "queue/R00a1.json")["run_id"]
    st = get(parent / "state.json")
    assert study["parents"] == [parent.name] and st["status"] == "verified"
    assert study["receipts"]["R00a1"] == st["receipt"] == sha(parent / "review.json")
    reviewed = get(parent / "review.json")["details"]
    index = parent / "products.json"
    assert sha(index) == reviewed["banks"]
    cpu = R / "runs" / reviewed["cpu"]
    certified = R / "bank/certified.json"
    assert sha(certified) == sha(cpu / "review.json") == _CPU
    assert get(cpu / "frozen.json")["parent"] == parent.name
    plans, products, hashes = get(orders), get(index), get(certified)["products"]
    assert plans.keys() == products.keys() == hashes.keys()
    assert all(products[name]["normal"] == hashes[name] for name in products)
    assets = [R / "analyses/D01.json", root / "receipt.json", root / "study.json", orders,
              parent / "review.json", index, certified, cpu / "review.json"]
    meta = dict(D01=root.name, R00a1=parent.name, R00cpu=cpu.name, orders_sha=sha(orders),
                index_sha=sha(index), certification_sha=_CPU,
                assets=[str(p.relative_to(R)) for p in assets])
    return meta, plans, products


def config():
    """Frozen source IDs and relative asset paths for launch.py."""
    return _sources()[0].copy()


class _Builder:
    """One product at a time. Only quality workers keep a builder across requests."""

    @classmethod
    def open(cls, name, pin):
        _, plans, products = _sources()
        index = products[name]
        folder = R / "bank" / name
        assert sha(folder / "verified.json") == index["stamp"]
        record = get(folder / "verified.json")
        assert record["product"] == name and record["revision"] == MODEL_REVISION
        assert record["files"] == index["files"]
        assert record["fields"]["merger"]["shape"] == [index["images"] * 576, DIM]
        assert sha(folder / "loo_pairs.npy") == index["files"]["loo_pairs.npy"]["sha"]
        assert sha(folder / "normal.npy") == index["normal"]
        pairs = np.load(folder / "loo_pairs.npy", allow_pickle=False)
        original = np.load(folder / "normal.npy", allow_pickle=False)[:, 0]
        assert np.array_equal(pairs.min(1), original)
        return cls(folder, record, plans[name], pairs, pin)

    def __init__(self, folder, record, plan, pairs, pin):
        self.folder, self.record, self.plan = folder, record, plan
        self.pairs, self.pin = pairs, pin
        self.ids = [t["id"] for t in record["refs"]]
        n = len(self.ids)
        assert plan["n"] == n == len(set(self.ids)) and digest(self.ids) == plan["ordered_id_hash"]
        assert pairs.shape == (n, n, 576) and pairs.dtype == np.float32
        self.maps, self.banks, self.hosts = {}, {}, {}

    def _loo(self, method, cap):
        order = self.plan["methods"][method]["order"]
        ids = tuple(sorted(order[:cap]))
        if ids not in self.maps:
            idx, values = subset(self.pairs, order, cap)
            assert idx.tolist() == list(ids)
            self.maps[ids] = values
        return ids, self.maps[ids]

    def _read(self, ids):
        """Copy selected image slices only, in original order. Check each against R00."""
        if ids not in self.banks:
            shape = self.record["fields"]["merger"]["shape"]
            rows = torch.empty((len(ids) * 576, shape[1]), dtype=torch.bfloat16,
                               device="cpu", pin_memory=self.pin)
            with safe_open(self.folder / "bank.safetensors", framework="pt", device="cpu") as archive:
                source = archive.get_slice("merger")
                assert source.get_shape() == shape
                for j, i in enumerate(ids):
                    block = source[i * 576:(i + 1) * 576]
                    assert block.dtype == rows.dtype
                    assert sha_tensor(block) == self.record["refs"][i]["visual_hash"]
                    rows[j * 576:(j + 1) * 576].copy_(block)
            signature = sha_tensor(rows)
            if len(ids) == len(self.ids):
                assert signature == self.record["fields"]["merger"]["sha"]
            self.banks[ids] = rows, signature
        return self.banks[ids]

    def host(self, arm):
        s = SPECS[arm]
        ids, _ = self._loo(s.method, s.search)
        risk_ids, loo = self._loo(s.method, s.risk)
        key = (s.base, ids, risk_ids)
        if key not in self.hosts:
            raw, signature = self._read(ids)
            data = dict(product=self.record["product"], base=s.base, indices=list(ids),
                        distribution_indices=list(risk_ids), merger_sha=signature,
                        selected_ids_sha=digest([self.ids[i] for i in ids]),
                        distribution_ids_sha=digest([self.ids[i] for i in risk_ids]),
                        loo_sha=row_signature(loo), original_n=len(self.ids))
            if s.base == MERGER:
                assert ids == risk_ids
                window = local_stats(torch.from_numpy(loo), 3, FULL_GRID)
                data["window_sha"] = sha_tensor(window)
                if len(ids) == len(self.ids):
                    assert data["window_sha"] == self.record["fields"]["window3"]["sha"]
                if self.pin:
                    window = window.pin_memory()
            else:
                window = None
            self.hosts[key] = _Host(data, raw, window, loo)
        return self.hosts[key]


class _Host:
    """Only the deployment tensors and fitted statistics, no ownership of the builder."""

    def __init__(self, data, raw, window, loo):
        self.name = data["product"]
        self.base = data["base"]
        self.raw = {"merger": raw}
        if self.base == MERGER:
            self.raw["window3"] = window
            fitted = fit(loo[:, None, :])
            self.stats = {MERGER: fitted}
            aux = sum(x.nbytes for pair in fitted.values() for x in pair)
        else:
            self.dist = np.partition(loo, -2, axis=1)[:, -2].copy()
            aux = self.dist.nbytes
        tensor_bytes = sum(t.nbytes for t in self.raw.values())
        self.resident_bytes = tensor_bytes + aux
        self.metadata = dict(**data, resident_bytes=self.resident_bytes, tensor_bytes=tensor_bytes,
                             statistic_bytes=aux, pinned=raw.is_pinned())
        self.signature = digest(self.metadata)
        self.key = (data["merger_sha"], tuple(data["indices"]))
        self.path = dict(reduced=True, search_n=len(data["indices"]),
                         risk_n=len(data["distribution_indices"]),
                         bank_signature=self.signature, resident_bytes=self.resident_bytes,
                         search_reduced=len(data["indices"]) < data["original_n"],
                         risk_reduced=len(data["distribution_indices"]) < data["original_n"])

    def pick(self, p, k=192):
        """Isolated request for timing. Materialize every required signal inside this call."""
        return self._run(p, k, None)

    def _run(self, p, k, search_cache):
        # Only the identical product, selected reference rows AND same query may share a
        # completed search. Residual/neighbor lookup always starts from this physical bank.
        cached = self.base == "ag" and search_cache is not None and self.key in search_cache
        if cached:
            a, gram = search_cache[self.key]
            f = SimpleNamespace(p=p, bank=self, a=a, gram=gram, transferred=0)
        else:
            f = Fields(p, self)
        order, info = route(f, self.base, k)
        if search_cache is not None:
            if self.key not in search_cache:
                search_cache[self.key] = f.a.cpu(), f.gram
            a = search_cache[self.key][0].numpy()
            info.update(maps_sha=row_signature(a), second=float(np.partition(a, -2)[-2]))
        info.update(self.path, bank_bytes=f.transferred, search_reused=cached)
        return order, info


def preload(name, arm, *, pin=True):
    """Prepare exactly one timing arm, retaining no full-bank storage or query state."""
    return _Builder.open(name, pin).host(arm)


def pick(f, arm, k=192):
    """worker.py extension. Ignore f.saved (including its full-bank a and nn)."""
    if not hasattr(f.bank, "_reduced_builder"):
        f.bank._reduced_builder = _Builder.open(f.bank.name, f.bank.pinned)
    builder = f.bank._reduced_builder
    host = builder.host(arm)
    if not hasattr(f, "_reduced_cache"):
        f._reduced_cache = {}, {}
    searches, routes = f._reduced_cache
    key = (host.signature, k)
    if key in routes:
        order, info = routes[key]
        return order, dict(info, bank_bytes=0, search_reused=True, route_reused=True)
    order, info = host._run(f.p, k, searches)
    info["route_reused"] = False
    routes[key] = order, info.copy()
    return order, info


def audit_support():
    """CPU-only cross-check of registered orders and LOO statistics. No feature loads."""
    result = {}
    for name in _sources()[1]:
        b = _Builder.open(name, False)
        n = len(b.ids)
        for method in ("cover", "random"):
            ids, loo = b._loo(method, 32)
            assert ids == tuple(range(n)) and np.array_equal(loo, b.pairs.min(1))
            assert sha_tensor(local_stats(torch.from_numpy(loo), 3, FULL_GRID)) == b.record["fields"]["window3"]["sha"]
            for cap in (4, 8, 16):
                idx, maps = b._loo(method, cap)
                assert len(idx) == min(cap, n) and maps.shape == (len(idx), 576)
                assert (maps >= loo[list(idx)]).all()
        result[name] = n
    return result
