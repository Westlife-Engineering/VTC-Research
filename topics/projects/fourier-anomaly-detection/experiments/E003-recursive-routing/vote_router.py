"""R74. Real LF residual retrieval from a fixed set of original merger rows."""
from __future__ import annotations

import numpy as np
import torch

from control import digest, get, sha
import direction_router as dr
from route_arms import row_signature
from runio import sha_tensor
from study import path_for


METHODS = ("random", "random_quota", "vote", "vote_quota")
ARMS = ["r74_"+m for m in METHODS]
CHECK = "r74_identity"
ALL = ARMS + [CHECK]
RULE = dict(zip(ALL, (*METHODS, "identity"), strict=True))
PARENT, ANCHOR = dr.PARENT, "r71_identity"
INPUTS = ("D01", "D71", "D74")
CONTROL = {"smoke": "R71s", "regression": "R71v", "A": "R71"}
BUDGET, CELLS, WIDTH = 4608, 576, 3584


def needs(arm):
    if arm not in RULE:
        raise KeyError(arm)
    return dr.needs(ANCHOR)


def _random(ids):
    """Reconstruct the seed and per-image prefixes independently of D74's inverse ranks."""
    n = len(ids)
    rng = np.random.Generator(np.random.PCG64(int(digest([42, "R74", ids]), 16)))
    order = rng.permutation(n*CELLS)
    groups = [order[order//CELLS == i][:BUDGET//n] for i in range(n)]
    return dict(random=np.sort(order[:BUDGET]), random_quota=np.sort(np.concatenate(groups)))


def validate(ids, stamp, merger, prior, whole, book):
    """Bind D74 selections and the D71 whole-image control to the original ordered bank."""
    dr.validate(ids, stamp, merger, prior, whole)
    n = len(ids)
    assert all(book[k] == whole[k] for k in ("n", "ordered_id_hash", "stamp", "merger_sha"))
    assert set(book["methods"]) == set(METHODS)
    random = _random(ids)
    methods = {}
    for name in (*METHODS, "identity"):
        if name == "identity":
            item = whole["methods"][name]
            pos = dr.positions(n, item["indices"]).numpy()
        else:
            item = book["methods"][name]
            pos = np.asarray(item["positions"])
        assert pos.shape == (BUDGET,) and pos.dtype == np.int64
        assert pos[0] >= 0 and pos[-1] < n*CELLS and np.all(np.diff(pos) > 0)
        assert row_signature(pos) == item["positions_sha"] and len(bytes.fromhex(item["merger_sha"])) == 32
        assert item["raw_bytes"] == BUDGET*WIDTH*2
        owners = np.bincount(pos//CELLS, minlength=n)
        if name.endswith("_quota"):
            assert np.all(owners == BUDGET//n)
        if name in random:
            assert np.array_equal(pos, random[name])
        if name != "identity":
            metrics = item["metrics"]
            assert metrics["min_quota"] == owners.min() and metrics["max_quota"] == owners.max()
            assert metrics["hit_images"] == np.count_nonzero(owners)
        methods[name] = dict(positions=pos, positions_sha=item["positions_sha"],
                             merger_sha=item["merger_sha"], raw_bytes=item["raw_bytes"],
                             owners=owners.tolist(), short_ids=item.get("indices"))
    assert methods["identity"]["short_ids"] is not None
    return methods


def _subset(product, method):
    raw = product.raw["merger"]
    if not hasattr(product, "_r74_plan"):
        assert raw.shape == (product.n*CELLS, WIDTH) and raw.dtype == torch.bfloat16
        assert raw.device.type == "cpu" and raw.is_contiguous() and product.n == len(product.ids)
        stamp = sha(product.folder/"verified.json")
        plans = [get(path_for(tag, "out/orders.json"))[product.name] for tag in INPUTS]
        methods = validate(product.ids, stamp, sha_tensor(raw), *plans)
        product._r74_plan = methods, {}
    methods, short = product._r74_plan
    entry = methods[method]
    if method not in short:
        sub = raw.index_select(0, torch.from_numpy(entry["positions"]))
        assert sub.shape == (BUDGET, WIDTH) and sub.is_contiguous()
        assert sub.nbytes == entry["raw_bytes"] == sub.untyped_storage().nbytes()
        assert sha_tensor(sub) == entry["merger_sha"]
        short[method] = sub
    return entry, short[method]


def overlap(full, local, pos, n, loss, parent, order):
    """Map local neighbors back to exact original row numbers before comparing rankings."""
    assert pos.dtype == local.dtype == np.int64 and 0 <= local.min() <= local.max() < len(pos)
    assert 0 <= full.min() <= full.max() < n*CELLS
    original = pos[local]
    # R71's overlap kernel on the original row coordinate system. The only
    # image-level statistic in that kernel is availability. Replace both
    # availability counts with membership in the actual, nonrectangular bank.
    back, stats = dr.overlap(full, original, list(range(n)), loss, parent, order)
    assert np.array_equal(back, original)
    keep = np.zeros(n*CELLS, dtype=bool)
    keep[pos] = True
    present = keep[full]
    stats.update(slots_present=int(present.sum()), first_present=int(present[:, 0].sum()))
    assert stats["slots_same"] <= stats["slots_present"] and stats["first_same"] <= stats["first_present"]
    return original, stats


def pick(f, arm, k=192):
    method = RULE[arm]
    assert k == 192 and dr.lp.NEIGHBORS == dr.NN
    if not hasattr(f, "_r74"):
        f._r74 = (f.p, f.bank, f.p.query, dr._start(f, k))
    p, product, query, state = f._r74
    assert p is f.p and product is f.bank and query is p.query
    if state["common"]["branch"] == "H":
        return state["order"], dict(state["common"])
    item, sub = _subset(product, method)
    # Full nn is a parent witness only. This is a new search over 4,608 actual BF16 rows.
    q = f.query
    small = dr.lp.unit_rows(sub.to(q.device))
    nn = dr.lp.neighbors(q, small, verify=state["audit"])
    vec, fallback = dr.directions(q, small, nn)
    matrix = dr.lp._residual_gram(q, small, nn)
    assert torch.equal(matrix, vec @ vec.T)
    residual = matrix.cpu().numpy()
    order, detail = dr.lp.native.select(dr.lp.LOW, dr.lp.FULL_GRID, k, f.gram, f.maps[0], residual, trace=False)
    assert detail["action"] == dr.lp.LOW and detail["steps"] == k
    loss = dr.errors(state["vec"], vec)
    original, stats = overlap(state["full"], nn.cpu().numpy(), item["positions"], product.n,
                              loss, state["order"], order)
    if arm == CHECK:
        assert state["audit"]
        mapped, control = dr.overlap(state["full"], nn.cpu().numpy(), item["short_ids"],
                                     loss, state["order"], order)
        assert np.array_equal(mapped, original) and control == stats
    info = dict(state["common"], method=method, positions_sha=item["positions_sha"],
                subset_sha=item["merger_sha"], subset_bytes=sub.nbytes,
                full_nn=state["full_nn"], short_nn=sha_tensor(nn), original_nn=row_signature(original),
                residual_sha=row_signature(residual), full_fallback=state["full_fallback"],
                fallback=fallback, diagnostic=stats)
    if arm == CHECK:
        info["short_ids"] = item["short_ids"]
    return order, info


def audit(root, frozen):
    from vote_verify import audit as check
    return check(root, frozen)
