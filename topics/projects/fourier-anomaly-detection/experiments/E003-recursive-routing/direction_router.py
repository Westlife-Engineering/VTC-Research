"""R71. Change only the eight reference images used to form LF residual directions."""
from __future__ import annotations

import numpy as np
import torch

from control import digest, get, sha
import low_prototype as lp
from prototype_memory import chosen, positions
from route_arms import row_signature
from runio import sha_tensor
from study import path_for


METHODS = ("random", "cover", "identity", "direction")
ARMS = ["r71_" + m for m in METHODS]
RULE = dict(zip(ARMS, METHODS, strict=True))
PARENT = lp.PARENT
ANCHOR = "r27_small10"
CELLS, CAP, NN = 576, 8, 10


def needs(arm):
    if arm not in RULE:
        raise KeyError(arm)
    return lp.needs(ANCHOR)


def orders(name):
    return (get(path_for("D01", "out/orders.json"))[name],
            get(path_for("D71", "out/orders.json"))[name])


def validate(ids, stamp, merger, prior, plan):
    n = len(ids)
    assert n in (12, 32) and len(set(ids)) == n == prior["n"] == plan["n"]
    assert plan["ordered_id_hash"] == digest(ids) == prior["ordered_id_hash"]
    assert plan["stamp"] == stamp and plan["merger_sha"] == merger
    assert set(plan["methods"]) == set(METHODS)
    for key, item in plan["methods"].items():
        order, idx = item["order"], item["indices"]
        assert sorted(order) == list(range(n)) and all(type(i) is int for i in order)
        assert idx == sorted(order[:CAP]) and item["ids_sha"] == digest([ids[i] for i in idx])
        assert sha_tensor(positions(n, idx)) == item["positions_sha"]
        assert len(bytes.fromhex(item["merger_sha"])) == 32
        if key in ("random", "cover"):
            assert order == prior["methods"][key]["order"]
        if key == "random":
            assert idx == chosen(ids, prior)


def _subset(product, method):
    raw = product.raw["merger"]
    if not hasattr(product, "_r71_plan"):
        assert raw.shape == (product.n * CELLS, 3584)
        assert raw.dtype == torch.bfloat16 and raw.device.type == "cpu" and raw.is_contiguous()
        prior, plan = orders(product.name)
        stamp = sha(product.folder / "verified.json")
        validate(product.ids, stamp, sha_tensor(raw), prior, plan)
        product._r71_plan = (plan["methods"], {})
    methods, prepared = product._r71_plan
    item = methods[method]
    if method not in prepared:
        sub = raw.view(product.n, CELLS, -1)[item["indices"]].flatten(0, 1).contiguous()
        assert sub.shape == (CAP * CELLS, 3584) and sha_tensor(sub) == item["merger_sha"]
        prepared[method] = sub
    return item, prepared[method]


def directions(q, bank, nn):
    """Mirror bank.router._residual_gram up to the matrix product, including accumulation order."""
    assert q.dtype == bank.dtype == torch.float32 and nn.dtype == torch.int64
    assert nn.shape == (len(q), NN) and bank.shape[1] == q.shape[1]
    total = torch.zeros_like(q)
    for column in nn.unbind(1):
        total.add_(bank.index_select(0, column))
    delta = q - total / NN
    norm = torch.linalg.vector_norm(delta, dim=1, keepdim=True)
    fallback = norm < lp.EPS
    return torch.where(fallback, q, delta / norm.clamp_min(lp.EPS)), int(fallback.sum().item())


def errors(full, sub):
    """Cosine distance of the actual FP32 directions. Omit undefined directions from the mean."""
    assert full.shape == sub.shape and full.dtype == sub.dtype == torch.float32
    a, b = full.double(), sub.double()
    mag = torch.linalg.vector_norm(a, dim=1) * torch.linalg.vector_norm(b, dim=1)
    cos = (a * b).sum(1) / torch.where(mag > 0., mag, torch.ones_like(mag))
    values = torch.where(mag > 0., 1. - cos.clamp(-1., 1.), -1.)
    out = values.cpu().numpy()
    assert np.isfinite(out).all()
    return out


def overlap(full, small, ids, loss, parent, selected, cells=CELLS):
    """Compare original row numbers, with rank-sensitive and order-free counts kept separate."""
    assert full.shape == small.shape == (cells, NN) and loss.shape == (cells,)
    assert full.dtype == small.dtype == np.int64 and full.min() >= 0
    assert ids == sorted(set(ids)) and small.min() >= 0 and small.max() < cells * len(ids)
    assert (np.diff(np.sort(full, axis=1), axis=1) > 0).all()
    assert (np.diff(np.sort(small, axis=1), axis=1) > 0).all()
    original = np.asarray(ids, dtype=np.int64)[small // cells] * cells + small % cells
    present = np.isin(full // cells, ids)
    retained = (full[:, :, None] == original[:, None, :]).any(axis=2)
    assert not (retained & ~present).any()
    same = full == original
    kept = retained.sum(axis=1)
    valid = loss >= 0
    assert ((loss == -1.) | (valid & (loss <= 2.))).all()
    before, after = (np.zeros(cells, dtype=bool) for _ in range(2))
    for mask, order in ((before, parent), (after, selected)):
        assert np.min(order) >= 0 and np.max(order) < cells
        mask[order] = True
        assert mask.sum() == len(order)
    assert len(parent) == len(selected)
    result = dict(slots_present=int(present.sum()), slots_same=int(kept.sum()),
                  slots_rank=int(same.sum()), first_present=int(present[:, 0].sum()),
                  first_same=int(same[:, 0].sum()), all_rank=int(same.all(1).sum()),
                  all_same=int((kept == NN).sum()), overlap_hist=np.bincount(kept, minlength=NN+1).tolist(),
                  valid=int(valid.sum()), loss_sum=float(loss[valid].sum()),
                  loss_max=float(loss[valid].max(initial=0.)), shared=int((before & after).sum()))
    for key, mask in (("kept", before & after), ("removed", before & ~after), ("added", ~before & after)):
        result[key] = dict(cells=int(mask.sum()), slots_same=int(kept[mask].sum()),
                           first_same=int(same[mask, 0].sum()), valid=int((mask & valid).sum()),
                           loss_sum=float(loss[mask & valid].sum()))
    return original, result


def _start(f, k):
    # With R01 cache active the worker initially supplies nn and every map.
    audit = "nn" not in f.saved
    state = lp.original(f, k)
    if state["common"]["branch"] == "L":
        full = f.indices
        vec, fallback = directions(f.query, f.normal, full)
        assert np.array_equal((vec @ vec.T).cpu().numpy(), f.residual)
        if audit:
            assert torch.equal(full, lp.neighbors(f.query, f.normal, verify=True))
        state.update(audit=audit, full=full.cpu().numpy(), vec=vec,
                     full_nn=sha_tensor(full), full_fallback=fallback)
    return state


def pick(f, arm, k=192):
    method = RULE[arm]
    assert k == 192 and lp.NEIGHBORS == NN
    if not hasattr(f, "_r71"):
        f._r71 = _start(f, k)
    state = f._r71
    if state["common"]["branch"] == "H":
        return state["order"], dict(state["common"])
    item, sub = _subset(f.bank, method)
    q = f.query
    small = lp.unit_rows(sub.to(q.device))
    nn = lp.neighbors(q, small, verify=state["audit"])
    vec, fallback = directions(q, small, nn)
    matrix = lp._residual_gram(q, small, nn)
    assert torch.equal(matrix, vec @ vec.T)
    residual = matrix.cpu().numpy()
    order, detail = lp.native.select(lp.LOW, lp.FULL_GRID, k, f.gram, f.maps[0], residual, trace=False)
    assert detail["action"] == lp.LOW and detail["steps"] == k
    loss = errors(state["vec"], vec)
    original, stats = overlap(state["full"], nn.cpu().numpy(), item["indices"], loss, state["order"], order)
    info = dict(state["common"], method=method, short_ids=item["indices"], subset_sha=item["merger_sha"],
                full_nn=state["full_nn"], short_nn=sha_tensor(nn), original_nn=row_signature(original),
                residual_sha=row_signature(residual), full_fallback=state["full_fallback"], fallback=fallback,
                diagnostic=stats)
    return order, info


def audit(root, frozen):
    from direction_verify import audit as verify
    return verify(root, frozen)
