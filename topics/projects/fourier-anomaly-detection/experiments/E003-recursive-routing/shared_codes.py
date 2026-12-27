"""R80. Use one physical raw8 merger reference table for gate fitting, retrieval and LF/J."""
from __future__ import annotations

import base64

import numpy as np
import torch

import code_router as cr
from control import digest, get, sha
import joint
import live_cuts as lc
from route_arms import row_signature as sig
from runio import sha_tensor
from study import path_for
import support


PARENT, ANCHOR = cr.PARENT, cr.RAW8
CHECK, CHECK_RAW8 = "r80_identity", "r80_raw8"
ACTION, GATE, BOTH, A_ONLY = ARMS = ["r80_01", "r80_10", "r80_11", "r80_a_only"]
ALL = [CHECK, CHECK_RAW8, *ARMS]
# Each bit is 1 for raw8. The final bit is only consumed if LF runs.
RULE = {CHECK: (0, 0, 0), CHECK_RAW8: (0, 0, 1), ACTION: (0, 1, 1),
        GATE: (1, 0, 0), BOTH: (1, 1, 1), A_ONLY: (0, 1, 0)}
lp = cr.dr.lp
CELLS, WIDTH = 576, cr.mc.WIDTH


def needs(arm):
    if arm not in RULE:
        raise KeyError(arm)
    return lc.needs(PARENT)


def payload(x):
    assert x.dtype == np.float32 and np.isfinite(x).all()
    return base64.b64encode(x.tobytes()).decode("ascii")


def fit(normal):
    assert normal.ndim == 3 and normal.shape[1:] == (4, CELLS) and len(normal) in (12, 32)
    assert normal.dtype == np.float32 and 0 <= normal.min() <= normal.max() <= 2
    x = normal.astype(np.float64)
    layers = lc.bg.old.location_scale(x, (0, 2))
    mad = lc.bg.old.location_scale(lc._maxmix(x, layers))
    return dict(layers=layers, mad=mad)


def parameters(fitted):
    data = np.concatenate([a.ravel() for k in ("layers", "mad") for a in fitted[k]])
    assert data.dtype == np.float64 and data.shape == (10,) and np.isfinite(data).all()
    return data.tolist()


def swap(normal, a):
    assert normal.dtype == a.dtype == np.float32 and a.shape == normal[..., 0, :].shape
    x = normal.copy()
    x[..., 0, :] = a
    return x


def cross_loo(query, reference, n):
    """Same 576 x 2048 GPU products and reduction order as support.pairwise."""
    assert n >= 2 and query.ndim == 2 and query.shape == reference.shape and len(query) == n*CELLS
    assert query.dtype == reference.dtype == torch.float32 and query.device == reference.device
    result = query.new_empty((n, n, CELLS))
    for i, block in enumerate(query.split(CELLS)):
        sims = torch.cat([block @ b.T for b in reference.split(2048)], 1)
        result[i] = (1.-sims.view(CELLS, n, CELLS).amax(2).clamp(-1, 1)).T
        result[i, i].fill_(2)
    return result


def certify(original, coded, product):
    """GPU build. The raw queries are independent of the reference encoding."""
    n = product.n
    path = product.folder/"loo_pairs.npy"
    assert sha(path) == product.receipt["files"]["loo_pairs.npy"]["sha"]
    expected = np.load(path, allow_pickle=False)
    old = support.pairwise(original, n).cpu().numpy()
    assert old.shape == expected.shape == (n, n, CELLS) and old.dtype == expected.dtype == np.float32
    assert np.array_equal(old, expected) and sig(old) == sig(expected)
    assert sig(old.min(1)) == product.receipt["loo_hash"] == sig(product.normal[:, 0])
    changed = cross_loo(original, coded, n).cpu().numpy()
    assert 0 <= changed.min() <= changed.max() <= 2
    assert np.all(changed[np.arange(n), np.arange(n)] == 2)
    raw8_a = changed.min(1)
    normal8 = swap(product.normal, raw8_a)
    fits = fit(product.normal), fit(normal8)
    assert parameters(fits[0]) == parameters(lc._fit(product, lc.NO_MEAN)[0])
    audit = dict(pair0_sha=sig(old), pair8_sha=sig(changed), loo0_sha=sig(old.min(1)),
                 loo8_sha=sig(raw8_a), normal_sha=product.normal_sha, normal8_sha=sig(normal8),
                 middle_sha=sig(product.normal[:, 1:]), fit0=parameters(fits[0]), fit8=parameters(fits[1]))
    return fits, audit, payload(raw8_a)


def _banks(product, device):
    raw = product.raw["merger"]
    cold = None
    if not hasattr(product, "_r80"):
        assert raw.shape == (product.n*CELLS, WIDTH) and len(product.ids) == product.n
        assert raw.dtype == torch.bfloat16 and raw.device.type == "cpu" and raw.is_contiguous()
        path = path_for("D79", "out/orders.json")
        plan = get(path)[product.name]
        stamp = sha(product.folder/"verified.json")
        methods = cr.validate(product.ids, stamp, sha_tensor(raw), plan)
        code = methods["raw8"]
        original = lp.unit_rows(raw.to(device))
        coded = cr._unit(raw, "raw8", code, device)
        assert original.shape == coded.shape and original.nbytes == coded.nbytes == 2*raw.nbytes
        fits, audit, encoded = certify(original, coded, product)
        audit.update(n=product.n, ids=digest(product.ids), stamp=stamp, raw_sha=sha_tensor(raw),
                     packed_sha=code["packed_sha"], decoded_sha=code["decoded_sha"])
        assert audit["raw_sha"] == code["raw_sha"]
        cold = dict(proof=audit, loo8=encoded, bf16_upload=raw.nbytes, code_upload=code["bytes"],
                    decoded_audit_download=code["decoded_bytes"], pair_download=2*product.n**2*CELLS*4,
                    unit_bytes=original.nbytes+coded.nbytes)
        product._r80 = (product.name, raw, device, (original, coded), fits, digest(audit))
    name, source, where, units, fits, proof = product._r80
    assert name == product.name and source is raw and where == device
    return units, fits, proof, cold


def logical(n, arm, branch):
    """Uncached per-arm required table sizes. Not measured transfers of this multi-arm job."""
    gate, a, residual = RULE[arm]
    used = {gate, a}
    if branch == "L":
        used.add(residual)
    unit = n*CELLS*cr.mc.WIDTH
    bf16, raw8 = int(0 in used)*2*unit, int(1 in used)*unit
    middle = n*3*2304*1280*2
    return dict(logical_bf16=bf16, logical_raw8=raw8, logical_middle=middle,
                logical_bytes=bf16+raw8+middle, logical_fit=80)


def _finish(a, parts, audit, low):
    nn = lp._nearest(parts).contiguous() if low else None
    if audit:
        dist = torch.cat(parts, 1)
        assert torch.equal(dist.min(1).values, a)
        if low:
            assert torch.equal(nn, torch.argsort(dist, dim=1, stable=True)[:, :lp.NEIGHBORS])
    return nn


def _residual(q, bank, ids):
    residual = lp._residual_gram(q, bank, ids)
    direction, fallback = cr.dr.directions(q, bank, ids)
    assert torch.equal(residual, direction @ direction.T)
    host = residual.cpu().numpy()
    return host, dict(nn_sha=sha_tensor(ids), residual_sha=sig(host), fallback=fallback)


def choose(branch, a, gram, residual, k=192):
    assert branch in ("L", "H") and k == 192
    if branch == "H":
        assert residual is None
        return joint.select(a, gram, k, "joint")[0]
    assert residual is not None
    order, proof = lp.native.select(lp.LOW, lp.FULL_GRID, k, gram, a, residual, trace=False)
    assert proof["action"] == lp.LOW and proof["steps"] == k
    return order


def _query(f, k):
    assert k == 192 and lp.NEIGHBORS == 10
    audit = "nn" not in f.saved
    cached_bytes = sum(t.nbytes for t in f.saved.values())
    assert (not f.saved) if audit else set(f.saved) == {"a", "nn", "layer8", "layer16", "layer24", "similarity"}
    q = f.query
    assert not q.is_cuda or not torch.backends.cuda.matmul.allow_tf32
    assert q.shape == (CELLS, WIDTH) and q.dtype == torch.float32 and f.p.query.dtype == torch.bfloat16
    units, fits, proof, cold = _banks(f.bank, q.device)
    before = f.maps
    a8, parts = lp._similarities(q, units[1])
    after = swap(before, a8.cpu().numpy())
    maps = before, after
    routes = [lc.classify(PARENT, x, fit0, k) for x, fit0 in zip(maps, fits, strict=True)]
    low = any(r[0] == "L" for r in routes)
    coded = _finish(a8, parts, audit, low)
    del parts
    residuals = []
    if audit:
        assert torch.equal(f.normal, units[0])
        a0, parts = lp._similarities(q, units[0])
        assert torch.equal(a0, f.a)
        old = _finish(a0, parts, True, low)
        if low:
            assert torch.equal(old, f.indices)
        del parts
    if low:
        for bank, ids in zip(units, (f.indices, coded), strict=True):
            residuals.append(_residual(q, bank, ids))
        if audit:
            assert np.array_equal(f.residual, residuals[0][0])
    gram = f.gram
    metadata = dict(support_sha=proof, gram_sha=sig(gram), middle_sha=sig(before[1:]),
                    a0_sha=sig(before[0]), a8_sha=sig(after[0]))
    first = dict(cold=cold, query_fields=payload(np.vstack((before, after[0]))),
                 map_upload=f.transferred, cached_field_upload=cached_bytes,
                 maps_download=before.nbytes+a8.nbytes, gram_download=gram.nbytes,
                 residual_download=sum(x.nbytes for x, _ in residuals),
                 nn_audit_download=f.indices.nbytes+coded.nbytes if low else 0,
                 residual_audit_download=f.residual.nbytes if audit and low else 0)
    return dict(prompt=f.p, query=f.p.query, product=f.bank, routes=routes, maps=maps, residuals=residuals,
                gram=gram, metadata=metadata, first=first)


def pick(f, arm, k=192):
    gate, anomaly, center = RULE[arm]
    assert k == 192
    if not hasattr(f, "_r80"):
        f._r80 = _query(f, k)
    state = f._r80
    assert state["prompt"] is f.p and state["query"] is f.p.query and state["product"] is f.bank
    branch, action, signals = state["routes"][gate]
    low = branch == "L"
    residual, evidence = state["residuals"][center] if low else (None, {})
    maps = state["maps"]
    order = choose(branch, maps[anomaly][0], state["gram"], residual, k)
    info = dict(state["metadata"], gate_arm=lc.NO_MEAN, branch=branch, action=action, signals=signals,
                gate_code=gate, action_code=anomaly, center_code=center if low else None,
                maps_sha=sig(maps[gate]), gate_merger_sha=sig(maps[gate][0]),
                merger_sha=sig(maps[anomaly][0]), steps=k, x=None, tracks={action: k},
                residual_used=low, dual=False, local_used=False, **evidence,
                **logical(f.bank.n, arm, branch))
    if "first" in state:
        info["shared"] = state.pop("first")
    return order, info


def audit(root, frozen):
    from shared_code_verify import audit as verify
    return verify(root, frozen)
