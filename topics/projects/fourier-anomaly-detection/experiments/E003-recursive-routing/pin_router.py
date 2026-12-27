"""R88. Full BF16 support, physical two-cell middle-layer queries, one LF/UB track."""
from __future__ import annotations

import hashlib
import json
import numpy as np
import torch

from control import digest
from frontend import Fields, Product, TAP, FULL_GRID, native, normalize
from bank.policy import LOW_FIXED, UP_BASE, RISK_THRESHOLD, MAD_TO_SD
from e007.features import LAYER_IMAGE_CHUNK
from route_arms import row_signature
from runio import sha_tensor
from study import path_for


ARMS = ["r88_b_pin", "r88_a_pin", "r88_b_shift", "r88_full"]
GATES = ["r84_b_pin", "r84_a_pin", "r84_b_shift", "r64_all_ub"]
# Full query taps, followed by the cyclic offset applied to both nominated cells.
SPEC = dict(zip(ARMS, [((8, 24), 0), ((), 0), ((8, 24), 288), (TAP, 0)], strict=True))
FIELDS = ("merger", "layer8", "layer16", "layer24")
BLOCK = max(2304 * LAYER_IMAGE_CHUNK, 4608)
TRACE = ("gate_arm", "references", "fits_sha", "fit_sha", "bank_signature",
         "merger_bytes", "middle_bytes", "resident_bytes", "statistic_bytes")


def needs(arm):
    if arm not in SPEC:
        raise KeyError(arm)
    return TAP, FIELDS


def nominate(base):
    if (base.dtype != np.float32 or base.shape not in ((1, 576), (3, 576), (4, 576))
            or not 0 <= base.min() <= base.max() <= 2):
        raise ValueError("R88 invalid base")
    series = base.sum(0, dtype=np.float64)
    top = np.argsort(-series, kind="stable")[:2]
    return top, float(series[top].sum())


def _rows(p, tap, ids):
    """Select two window-order cells before converting, normalizing or searching."""
    raw = p.blocks[tap]
    assert raw.shape == (2304, 1280) and raw.dtype == torch.bfloat16 and raw.device == p.query.device
    idx = p.inverse
    if ids is not None:
        assert ids.shape == (2,) and ids.dtype == torch.long
        idx = ids if idx is None else idx.index_select(0, ids)
    if idx is None:
        return raw
    return raw.reshape(576, 4, 1280).index_select(0, idx).reshape(-1, 1280)


def _maxima(query, bank):
    """Keep the reference width fixed even when M=8. Do not pad the queries."""
    assert query.dtype == bank.dtype == torch.bfloat16 and query.device == bank.device
    assert query.ndim == bank.ndim == 2 and query.shape[1] == bank.shape[1]
    assert len(query) in (8, 2304) and BLOCK == 4608 and len(bank) and len(bank) % BLOCK == 0
    q = normalize(query)
    ref = normalize(bank)
    best = q.new_full((len(q),), -torch.inf)
    for part in ref.split(BLOCK):
        sim = q @ part.T
        assert sim.dtype == torch.float32 and sim.shape == (len(query), BLOCK)
        best = torch.maximum(best, sim.amax(1))
        del sim
    return best


def _search(f, arm, inspect):
    whole, offset = SPEC[arm]
    omitted = tuple(t for t in TAP if t not in whole)
    ledger = {}
    signatures = {}
    sparse = []

    def layer(t, ids):
        assert t not in ledger
        q = _rows(f.p, t, ids)
        raw = f.upload(f"layer{t}")
        assert raw.shape == (2304*f.bank.n, 1280)
        best = _maxima(q, raw)
        ledger[t] = len(best)
        if inspect:
            signatures[str(t)] = sha_tensor(best)
            if ids is not None:
                sparse.append(best.cpu().numpy().tolist())
        return (1. - best.clamp(-1, 1)).reshape(-1, 4).amax(1)

    base = torch.stack([f.a, *(layer(t, None) for t in whole)]).cpu().numpy()
    top, score = nominate(base)
    checked = []
    extra = None
    index_bytes = 0
    if omitted:
        checked = ((top + offset) % 576).tolist()
        # One int64 pair per request. Reuse that device index for all missing taps.
        idx = torch.tensor(checked, dtype=torch.long, device=f.device)
        index_bytes = idx.nbytes
        extra = torch.stack([layer(t, idx) for t in omitted]).cpu().numpy()
        assert extra.dtype == np.float32 and extra.shape == (len(omitted), 2)
        assert 0 <= extra.min() <= extra.max() <= 2
        score += float(extra.sum(dtype=np.float64))

    counts = [ledger[t] for t in TAP]
    assert counts == [2304 if t in whole else 8 for t in TAP]
    audit = dict(nominees=top.tolist(), checked_cells=checked, rows_per_tap=counts,
                 query_rows=sum(counts), pair_count=sum(counts)*2304*f.bank.n,
                 merger_pairs=576*576*f.bank.n, index_bytes=index_bytes)
    if inspect:
        audit.update(merger_sha=row_signature(base[0]), base_sha=row_signature(base),
                     maps_sha=None if omitted else row_signature(base), maxima_sha=signatures,
                     sparse=sparse, supplement_sha=None if extra is None else row_signature(extra))
    return base[0], score, audit


def _load(product, arm):
    gate = GATES[ARMS.index(arm)]
    data = path_for("G84", "out/fits.json").read_bytes()
    fingerprint = hashlib.sha256(data).hexdigest()
    entry = json.loads(data)[product.name]
    assert entry["n"] == product.n and entry["source"] == product.normal_sha
    assert entry["ids"] == digest(product.ids) and product.n == len(set(product.ids))
    stats = entry["gates"][gate]
    assert 0 < stats["mad"] and np.isfinite(stats["cut"])
    assert stats["cut"] == stats["median"] + RISK_THRESHOLD * MAD_TO_SD * stats["mad"]
    cut = np.float64(stats["cut"])
    key = digest(dict(file=fingerprint, product=product.name, gate=gate, cut=float(cut)))
    return cut, gate, fingerprint, key


class _Host:
    def __init__(self, product, arm):
        needs(arm)
        self.arm = arm
        self.n = product.n
        assert self.n in (12, 32)
        self.raw = {k: product.raw[k] for k in FIELDS}
        sizes = {k: v.nbytes for k, v in self.raw.items()}
        for k, v in self.raw.items():
            expected = (576*self.n, 3584) if k == "merger" else (2304*self.n, 1280)
            assert v.shape == expected and v.dtype == torch.bfloat16 and v.device.type == "cpu"
            assert v.is_contiguous() and sizes[k] == product.receipt["fields"][k]["bytes"]
        self.cut, gate, file_sha, key = _load(product, arm)
        signature = digest(dict(source=product.source_sha, normal=product.normal_sha,
                                ids=digest(product.ids), tensors=sizes))
        self.new_statistic_bytes = self.cut.nbytes
        total = sum(sizes.values())
        self.resident_bytes = total + self.new_statistic_bytes
        self.metadata = dict(gate_arm=gate, references=self.n, source=product.source_sha,
                             normal=product.normal_sha, fits_sha=file_sha, fit_sha=key,
                             bank_signature=signature, tensors=sizes, tensor_bytes=total,
                             merger_bytes=sizes["merger"], middle_bytes=total-sizes["merger"],
                             resident_bytes=self.resident_bytes, statistic_bytes=self.new_statistic_bytes,
                             pinned=all(t.is_pinned() for t in self.raw.values()))

    def pick(self, p, k=192, *, inspect=False):
        if p.shape != FULL_GRID or k != 192:
            raise ValueError("R88 requires a 24x24 raster and K=192")
        f = Fields(p, self)
        a, score, details = _search(f, self.arm, inspect)
        low = bool(score < self.cut)
        if low:
            residual = f.residual
        else:
            f._sim_parts = None
            residual = None
        action = LOW_FIXED if low else UP_BASE
        gram = f.gram
        order, info = native.select(action, FULL_GRID, k, gram, a, residual, trace=False)
        assert f.loaded == set(FIELDS) and f.transferred == self.metadata["tensor_bytes"]
        assert f._sim_parts is None and f._local is None
        assert low == ("nn" in f.saved) == (f._residual is not None)
        info.update(branch="L" if low else "H", residual_used=low, local_used=False, dual=False,
                    bank_bytes=f.transferred, signals=dict(pool=score, cut=float(self.cut)), **details)
        info.update({k: self.metadata[k] for k in TRACE})
        if inspect:
            info.update(gram_sha=row_signature(gram), nearest_sha=sha_tensor(f.indices[:, 0]) if low else None)
        return order, info


def bind(shared, arm):
    h = _Host(shared, arm)
    assert h.metadata["pinned"]
    return h


def preload(name, arm, *, pin=True):
    h = _Host(Product(name, needs(arm)[1], pin=pin), arm)
    assert not pin or h.metadata["pinned"]
    return h


def pick(f, arm, k=192):
    needs(arm)
    if not hasattr(f.bank, "_r88_hosts"):
        f.bank._r88_hosts = {}
    hosts = f.bank._r88_hosts
    if arm not in hosts:
        hosts[arm] = _Host(f.bank, arm)
    return hosts[arm].pick(f.p, k, inspect=True)


def audit(root, frozen):
    from pin_verify import audit as check
    return check(root, frozen)
