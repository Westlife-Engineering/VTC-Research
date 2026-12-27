"""R79. Change only LF's ten-neighbor indices and/or the corresponding center vectors."""
from __future__ import annotations

import json

import numpy as np
import torch

import direction_router as dr
import merger_codes as mc
from control import digest, get, sha
from route_arms import row_signature
from runio import sha_tensor
from study import path_for


PARENT, ANCHOR = dr.PARENT, "r27_full1"
METHODS = ("raw4", "mixed4", "raw8", "mixed8")
RAW4, MIXED4, RAW8, MIXED8, INDEX, CENTER = ARMS = [
    "r79_"+key for key in (*METHODS, "index", "center")]
CHECK = "r79_exact"
ALL = [CHECK, *ARMS]
RULE = {"r79_"+m: (m, m) for m in METHODS}
RULE.update({INDEX: ("mixed4", "full"), CENTER: ("full", "mixed4"), CHECK: ("full", "full")})


def needs(arm):
    if arm not in RULE:
        raise KeyError(arm)
    return dr.lp.needs(ANCHOR)


def validate(ids, stamp, merger, plan):
    n = len(ids)
    assert n == len(set(ids)) == plan["n"] and n in (12, 32)
    assert plan["ordered_id_hash"] == digest(ids)
    assert plan["stamp"] == stamp and plan["merger_sha"] == merger
    assert tuple(mc.MODES) == METHODS and set(plan["methods"]) == set(METHODS)
    zeros = set()
    for mode, item in plan["methods"].items():
        assert item["mode"] == mode
        assert item["meta"] == json.loads(json.dumps(mc.metadata(mode), allow_nan=False))
        assert item["rows"] == n*dr.CELLS and item["raw_sha"] == merger
        assert item["bytes"] == item["rows"]*mc.WIDTH*mc.bits(mode)//8
        assert item["raw_bytes"] == item["rows"]*mc.WIDTH*2 and item["decoded_bytes"] == item["raw_bytes"]*2
        assert type(item["zero_rows"]) is int and 0 <= item["zero_rows"] <= item["rows"]
        zeros.add(item["zero_rows"])
        for key in ("raw_sha", "packed_sha", "decoded_sha"):
            assert len(item[key]) == 64 and bytes.fromhex(item[key]).hex() == item[key]
    assert len(zeros) == 1
    return plan["methods"]


def _unit(raw, mode, item, device):
    packed = mc.encode(raw, mode)
    assert packed.is_contiguous() and packed.device.type == "cpu"
    assert packed.shape == (len(raw), mc.WIDTH*mc.bits(mode)//8)
    assert packed.dtype == (torch.uint8 if mc.bits(mode) == 4 else torch.int8)
    assert packed.nbytes == item["bytes"] and mc.fingerprint(packed) == item["packed_sha"]
    assert int((packed.view(torch.uint8).amax(1) == 0).sum()) == item["zero_rows"]
    payload = packed.to(device)
    assert payload.device == device and payload.nbytes == packed.nbytes
    decoded = mc.decode(payload, mode)
    assert decoded.shape == raw.shape and decoded.device == device and decoded.dtype == torch.float32
    actual = mc.fingerprint(decoded)
    if actual != item["decoded_sha"]:
        raise RuntimeError(f"D79 decoded bytes differ for {mode} on {device}: {actual} vs {item['decoded_sha']}")
    del packed, payload
    unit = dr.lp.unit_rows(decoded)
    assert unit.shape == raw.shape and unit.dtype == torch.float32 and unit.device == device
    return unit


def _banks(product, device):
    """The worker owns a single Product and replaces it on product boundaries."""
    raw = product.raw["merger"]
    loaded = 0
    if not hasattr(product, "_r79_bank"):
        assert raw.shape == (product.n*dr.CELLS, mc.WIDTH) and product.n == len(product.ids)
        assert raw.dtype == torch.bfloat16 and raw.is_contiguous() and raw.device.type == "cpu"
        plan = get(path_for("D79", "out/orders.json"))[product.name]
        methods = validate(product.ids, sha(product.folder/"verified.json"), sha_tensor(raw), plan)
        banks = {key: _unit(raw, key, methods[key], device) for key in METHODS}
        assert sha_tensor(raw) == plan["merger_sha"]
        loaded = sum(item["bytes"] for item in methods.values())
        product._r79_bank = product.name, raw, device, methods, banks
    name, source, where, methods, banks = product._r79_bank
    assert name == product.name and source is raw and where == device
    return methods, banks, loaded


def _lf(f, residual, k):
    order, detail = dr.lp.native.select(dr.lp.LOW, dr.lp.FULL_GRID, k, f.gram, f.maps[0],
                                        residual, trace=False)
    assert detail["action"] == dr.lp.LOW and detail["steps"] == k
    return order


def _exact(f, state, k):
    assert state["audit"]
    single, fallback = dr.lp.subtraction(f.query, f.normal, f.indices[:, 0], True)
    return dict(one_residual_sha=row_signature(single), one_order_sha=row_signature(_lf(f, single, k)),
                one_fallback=fallback)


def _sources(f, state, arm):
    lookup, center = RULE[arm]
    if arm == CHECK:
        return f.indices, f.normal, dict(code_upload=0)
    methods, banks, uploaded = _banks(f.bank, f.query.device)
    method = lookup if lookup != "full" else center
    receipt = methods[method]
    if lookup == "full":
        ids = f.indices
    else:
        # Keep only this image's small index tensors. INDEX and MIXED4 share the same search.
        ranks = state.setdefault("ranks", {})
        if lookup not in ranks:
            ranks[lookup] = dr.lp.neighbors(f.query, banks[lookup], verify=state["audit"]).contiguous()
        ids = ranks[lookup]
    bank = f.normal if center == "full" else banks[center]
    return ids, bank, dict(code_upload=uploaded, packed_sha=receipt["packed_sha"],
                           decoded_sha=receipt["decoded_sha"], packed_bytes=receipt["bytes"])


def pick(f, arm, k=192):
    lookup, center = RULE[arm]
    assert k == 192 and dr.lp.NEIGHBORS == dr.NN == 10
    if not hasattr(f, "_r79"):
        f._r79 = f.p, f.p.query, f.bank, dr._start(f, k)
    prompt, query, product, state = f._r79
    assert prompt is f.p and query is f.p.query and product is f.bank
    if state["common"]["branch"] == "H":
        return state["order"], dict(state["common"])
    q = f.query
    ix, bank, proof = _sources(f, state, arm)
    assert bank.shape == f.normal.shape == (product.n*dr.CELLS, q.shape[1])
    vec, fallback = dr.directions(q, bank, ix)
    matrix = dr.lp._residual_gram(q, bank, ix)
    assert torch.equal(matrix, vec @ vec.T)
    residual = matrix.cpu().numpy()
    order = _lf(f, residual, k)
    if arm == CHECK:
        assert np.array_equal(residual, f.residual) and np.array_equal(order, state["order"])
        proof.update(_exact(f, state, k))
    ids = ix.cpu().numpy()
    loss = dr.errors(state["vec"], vec)
    original, stats = dr.overlap(state["full"], ids, list(range(product.n)), loss, state["order"], order)
    assert np.array_equal(original, ids)
    return order, dict(state["common"], **proof, index_mode=lookup, center_mode=center,
                       raw_sha=product.receipt["fields"]["merger"]["sha"],
                       full_nn=state["full_nn"], nn_sha=row_signature(ids),
                       full_residual_sha=row_signature(f.residual), residual_sha=row_signature(residual),
                       full_fallback=state["full_fallback"], fallback=fallback, diagnostic=stats)


def audit(root, frozen):
    from code_verify import audit as check
    return check(root, frozen)
