"""R47. Hold the two original Z peaks, cross two equally sized exclusive sets by distance rank."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np

import disputed


PARENT = "c18_p_j"
S, T = "c18_p_a", "r26_z_a"
CHECK_S, CHECK_T = CONTROLS = ["r47_identity_a", "r47_identity_z"]
LOCK_A, LOCK_Z, LOCAL, REMOTE, BLIND = ARMS = [
    "r47_lock_a", "r47_lock_z", "r47_local_z", "r47_remote_z", "r47_blind"]
ALL = [*CONTROLS, *ARMS]
TRACE = ("anchors", "added_a", "added_z", "shared", "m", "take_a", "take_z",
         "changed_vs_s", "changed_vs_t", "changed_vs_lock_a", "changed_vs_lock_z",
         "d2_sum_a", "d2_sum_z", "d2_mean_a", "d2_mean_z", "d2_delta",
         "z_sha", "assigned_sha", "order_a_sha", "order_z_sha", "lock_a_sha",
         "lock_z_sha", "pairs_sha", "take_sha")
K = 192


def _sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def _lock(order, anchors):
    missing = anchors[~np.isin(anchors, order)]
    if not len(missing):
        return order.copy(), 0
    # Delete from the end, never evicting a peak already included in the parent.
    keep = np.ones(K, dtype=bool)
    eligible = np.flatnonzero(~np.isin(order, anchors))
    keep[eligible[-len(missing):]] = False
    return np.concatenate((order[keep], missing)), len(missing)


@dataclass(frozen=True)
class Pool:
    a: np.ndarray
    originals: dict
    anchors: np.ndarray
    common: np.ndarray
    pairs: np.ndarray
    d2: np.ndarray
    blind: np.ndarray
    meta: dict


def pool(a, z, visual_hash):
    """Build both true parents, including the second tie break after R26 reassignment."""
    a, z = np.asarray(a), np.asarray(z)
    if (a.shape != (576,) or a.dtype != np.float32 or not 0 <= a.min() <= a.max() <= 2
            or z.shape != (576,) or z.dtype != np.float64 or not np.isfinite(z).all()):
        raise ValueError("expected finite FP32 A and FP64 Z on a 24 by 24 grid")
    if (not isinstance(visual_hash, str) or len(visual_hash) != 64
            or any(c not in "0123456789abcdef" for c in visual_hash)):
        raise ValueError("expected the complete visual SHA256")
    rank_a = np.argsort(-a, kind="stable")
    rank_z = np.argsort(-z, kind="stable")
    assigned = np.empty_like(a)
    assigned[rank_z] = a[rank_a]
    s = rank_a[:K]
    t = np.argsort(-assigned, kind="stable")[:K]
    anchors = rank_z[:2]
    x, add_a = _lock(s, anchors)
    y, add_z = _lock(t, anchors)
    common = np.intersect1d(x, y)
    d2 = np.minimum(*(disputed.distance(int(i)) for i in anchors))

    def exclusive(left, right):
        own = np.setdiff1d(left, right)
        return own[np.lexsort((own, d2[own]))]

    pairs = np.column_stack((exclusive(x, y), exclusive(y, x))).astype(np.int64)
    m = len(pairs)
    assert m == K-len(common) and np.isin(anchors, common).all()
    ranks = np.arange(m)
    if m % 2:
        ranks = ranks[ranks != m//2]
    seed = int.from_bytes(hashlib.sha256(f"42|R47|{visual_hash}".encode("ascii")).digest(), "big")
    blind = np.zeros(m, dtype=bool)
    blind[np.random.Generator(np.random.PCG64(seed)).permutation(ranks)[:m//2]] = True
    meta = dict(anchors=anchors.tolist(), added_a=add_a, added_z=add_z, shared=len(common), m=m,
                z_sha=_sha(z), assigned_sha=_sha(assigned), order_a_sha=_sha(s), order_z_sha=_sha(t),
                lock_a_sha=_sha(x), lock_z_sha=_sha(y), pairs_sha=_sha(pairs))
    return Pool(a.copy(), {CHECK_S:s, CHECK_T:t, LOCK_A:x, LOCK_Z:y}, anchors, common,
                pairs, d2, blind, meta)


def choose(p, arm):
    if arm not in ALL:
        raise KeyError(arm)
    m = len(p.pairs)
    if arm in p.originals:
        return p.originals[arm].copy()
    rank = np.arange(m)
    take = {LOCAL: rank < m//2, REMOTE: rank >= m-m//2, BLIND: p.blind}[arm]
    assert take.sum() == m//2 and (not m%2 or not take[m//2])
    own = p.pairs[rank, take.astype(np.int64)]
    rest = np.concatenate((np.setdiff1d(p.common, p.anchors), own))
    return np.concatenate((p.anchors, disputed.ordered(p.a, rest)))


def describe(p, arm, order):
    assert order.dtype == np.int64 and order.shape == (K,) and len(np.unique(order)) == K
    chosen = np.zeros(576, dtype=bool)
    chosen[order] = True
    a, z = p.pairs.T
    keep_a, keep_z = chosen[a], chosen[z]
    if arm in ARMS:
        assert chosen[p.common].all() and np.all(keep_a != keep_z)
    if arm in (LOCAL, REMOTE, BLIND):
        assert np.array_equal(order[:2], p.anchors) and int(keep_z.sum()) == len(z)//2
    da, dz = p.d2[a[keep_a]], p.d2[z[keep_z]]
    changes = [K-int(chosen[p.originals[k]].sum()) for k in (CHECK_S, CHECK_T, LOCK_A, LOCK_Z)]
    if arm in ARMS:
        assert changes[2:] == [len(dz), len(da)]
    facts = dict(p.meta, take_a=len(da), take_z=len(dz),
                 changed_vs_s=changes[0], changed_vs_t=changes[1],
                 changed_vs_lock_a=changes[2], changed_vs_lock_z=changes[3],
                 d2_sum_a=int(da.sum()), d2_sum_z=int(dz.sum()),
                 d2_mean_a=float(da.mean()) if len(da) else None,
                 d2_mean_z=float(dz.mean()) if len(dz) else None,
                 d2_delta=int(p.d2[order].sum()-p.d2[p.originals[LOCK_A]].sum()),
                 take_sha=_sha(np.flatnonzero(keep_z).astype("<i8")))
    return {k:facts[k] for k in TRACE}


def select(a, z, visual_hash, arm):
    """Pure CPU high-branch witness. No model, support store, image ID or label."""
    p = pool(a, z, visual_hash)
    order = choose(p, arm)
    return order, describe(p, arm, order)


def needs(arm):
    if arm not in ALL:
        raise KeyError(arm)
    import live_cuts as live
    return live.needs(PARENT)


def _prepare(f):
    import live_cuts as live
    from route_arms import greedy, row_signature
    from runio import sha_tensor

    maps = f.maps
    fit, _ = live._fit(f.bank, live.NO_MEAN)
    branch, action, signals = live.classify(PARENT, maps, fit, K)
    info = dict(gate_arm=live.NO_MEAN, branch=branch, signals=signals,
                maps_sha=row_signature(maps), merger_sha=row_signature(maps[0]))
    if branch == "L":
        assert action == live.bg.old.LOW_FIXED
        low, meta = greedy(f, action, K)
        assert meta["steps"] == K and meta["action"] == action
        return f.bank, maps, dict(info, **meta, gram_sha=row_signature(f.gram)), low, None
    assert branch == "H" and action == live.JOINT
    z = live.bg.old.standardize(maps[None].astype(np.float64), fit["layers"]).mean(1)[0]
    return f.bank, maps, info, None, pool(maps[0], z, sha_tensor(f.p.query))


def pick(f, arm, k=K):
    needs(arm)
    if k != K:
        raise ValueError("R47 requires 192 rows")
    if not hasattr(f, "_r47"):
        f._r47 = _prepare(f)
    bank, maps, info, low, p = f._r47
    if bank is not f.bank or maps is not f.maps:
        raise ValueError("R47 state crossed query boundaries")
    if low is not None:
        return low.copy(), dict(info)
    order = choose(p, arm)
    if arm in CONTROLS:
        import high_transfer as ht
        mode = "identity" if arm == CHECK_S else "z"
        fit, _ = ht.live._fit(bank, ht.live.NO_MEAN)
        z = ht.live.bg.old.standardize(maps[None].astype(np.float64), fit["layers"]).mean(1)[0]
        field, _ = ht.transfer(maps[0], z, mode)
        assert np.array_equal(order, ht.choose(field, None, "a", k))
        assert _sha(field) == (info["merger_sha"] if arm == CHECK_S else p.meta["assigned_sha"])
    return order, dict(info, action=arm, steps=0, x=None, **describe(p, arm, order))


def audit(root, frozen):
    from anchor_cross_verify import audit as check
    return check(root, frozen)
