"""R59. Keep the first half of J and compare five one-to-one context choices."""
from __future__ import annotations

import hashlib
from math import fsum

import numpy as np


PARENT = "c18_p_j"
CHECK = "r59_identity"
SIM, BLIND, FAR, NEAR, FREE = ARMS = [
    "r59_sim", "r59_blind", "r59_far", "r59_near", "r59_free"]
ALL = [CHECK, *ARMS]
K, HALF = 192, 96
METRICS = ("pairs", "cos_sum", "d2_sum", "lower", "a_sum", "anchor_a_sum", "j_overlap",
           "sim_overlap", "fallback", "sim_fallback", "same_input", "same_order")
TRACE = (*METRICS, "hist", "parent_order_sha", "sim_bins_sha")


def _sha(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def _draw(bands, available, target, visual_hash):
    """Draw only by histogram. Assign the draw to matching anchor slots in order."""
    partners = np.empty(HALF, dtype=np.int64)
    for b, cells in enumerate(bands):
        slots = np.flatnonzero(target == b)
        if slots.size:
            key = f"42/r59/{visual_hash}/bin/{b}".encode("ascii")
            seed = int.from_bytes(hashlib.sha256(key).digest(), "big")
            rng = np.random.Generator(np.random.PCG64(seed))
            pool = cells[available[cells]]
            assert len(pool) >= len(slots)
            partners[slots] = rng.permutation(pool)[:len(slots)]
    return partners


def _assign(order, a, gram, available, mode, bins=None, target=None):
    keep = available.copy()
    fallback = 0
    partners = np.empty(HALF, dtype=np.int64)
    for slot, anchor in enumerate(order[:HALF]):
        if mode == SIM:
            valid = keep & (a < a[anchor])
        elif mode == FREE:
            valid = keep
        else:
            valid = keep & (bins == target[slot])
        ids = np.flatnonzero(valid)  # increasing cell ID resolves every exact tie
        if not len(ids):
            assert mode == SIM
            chosen = order[keep[order]][0]
            fallback += 1
        elif mode == NEAR:
            d2 = (ids//24 - anchor//24)**2 + (ids%24 - anchor%24)**2
            chosen = ids[d2.argmin()]
        elif mode == FAR:
            chosen = ids[gram[anchor, ids].argmin()]
        else:
            chosen = ids[gram[anchor, ids].argmax()]
        keep[chosen] = False
        partners[slot] = chosen
    return partners, fallback


def plan(order, a, gram, visual_hash):
    """CPU intervention on the actual 192-step J order and its unrounded FP32 Gram."""
    order, a, gram = np.asarray(order), np.asarray(a), np.asarray(gram)
    if (order.shape != (K,) or order.dtype.kind not in "iu" or order.min() < 0
            or order.max() >= 576 or np.unique(order).size != K):
        raise ValueError("expected 192 distinct cell numbers in [0,576)")
    if a.shape != (576,) or a.dtype != np.float32 or not 0 <= a.min() <= a.max() <= 2:
        raise ValueError("expected 576 finite FP32 distances in [0,2]")
    if gram.shape != (576, 576) or gram.dtype != np.float32 or not np.isfinite(gram).all():
        raise ValueError("expected a finite FP32 merger Gram")
    if (not isinstance(visual_hash, str) or len(visual_hash) != 64
            or any(c not in "0123456789abcdef" for c in visual_hash)):
        raise ValueError("expected a lowercase SHA256")
    order = order.astype(np.int64, copy=False)
    anchors, tail = order[:HALF], order[HALF:]
    available = np.ones(576, dtype=bool)
    available[anchors] = False
    bands = np.argsort(a, kind="stable").reshape(24, 24)
    bins = np.empty(576, dtype=np.int64)
    bins[bands] = np.arange(24)[:, None]
    sim, fallback = _assign(order, a, gram, available, SIM)
    target = bins[sim]
    results = {}
    for arm in ALL:
        if arm == CHECK:
            partners = tail
        elif arm == SIM:
            partners = sim
        elif arm == BLIND:
            partners = _draw(bands, available, target, visual_hash)
        else:
            partners, unused = _assign(order, a, gram, available, arm, bins, target)
            assert unused == 0
        if arm in (BLIND, FAR, NEAR):
            assert np.array_equal(bins[partners], target)
        new = np.concatenate((anchors, partners))
        assert len(np.unique(new)) == K
        d2 = (partners//24 - anchors//24)**2 + (partners%24 - anchors%24)**2
        overlap = np.intersect1d(partners, tail).size
        trace = dict(pairs=HALF, cos_sum=fsum(gram[anchors, partners]), d2_sum=int(d2.sum()),
                     lower=int(np.sum(a[partners] < a[anchors])), a_sum=fsum(a[partners]),
                     anchor_a_sum=fsum(a[anchors]), j_overlap=overlap,
                     sim_overlap=np.intersect1d(partners, sim).size,
                     fallback=fallback if arm == SIM else 0, sim_fallback=fallback,
                     same_input=int(overlap == HALF), same_order=int(np.array_equal(order, new)),
                     hist=np.bincount(bins[partners], minlength=24).tolist(),
                     parent_order_sha=_sha(order), sim_bins_sha=_sha(target))
        assert tuple(trace) == TRACE
        results[arm] = new, trace
    return results


def select(order, a, gram, visual_hash, arm):
    """Synthetic high-side selector. The worker independently verifies the supplied mother order."""
    if arm not in ALL:
        raise KeyError(arm)
    return plan(order, a, gram, visual_hash)[arm]


def needs(arm):
    if arm not in ALL:
        raise KeyError(arm)
    import live_cuts as lc
    return lc.needs(PARENT)


def _parent(f):
    import live_cuts as lc
    from paired_context_verify import confirm
    from runio import sha_tensor
    from route_arms import row_signature

    fit, _ = lc._fit(f.bank, lc.NO_MEAN)
    original, info = lc._execute(f, PARENT, fit, K, True)
    info.pop("bank_bytes")
    assert info["gate_arm"] == lc.NO_MEAN and info["steps"] == K
    assert info["branch"] in ("H", "L")
    if info["branch"] == "L":
        assert info["action"] == lc.bg.old.LOW_FIXED
        results = None
    else:
        assert info["action"] == lc.JOINT
        a, gram = f.a.cpu().numpy(), f.gram
        assert info["merger_sha"] == row_signature(a) and info["gram_sha"] == row_signature(gram)
        visual = sha_tensor(f.p.query)
        results = plan(original, a, gram, visual)
        # R01 does not retain the GPU-produced Gram. Verify exact winners while it is in memory.
        proofs = confirm(original, a, gram, visual, results)
        for arm, (_, trace) in results.items():
            trace["proof_sha"] = proofs[arm]
    return f.p, f.p.query, f.bank, original, info, results


def pick(f, arm, k=K):
    needs(arm)
    if k != K:
        raise ValueError("R59 requires 192 rows")
    if not hasattr(f, "_r59"):
        f._r59 = _parent(f)
    prompt, query, bank, original, info, results = f._r59
    if prompt is not f.p or query is not f.p.query or bank is not f.bank:
        raise ValueError("R59 state crossed a query boundary")
    if arm == CHECK:
        import live_cuts as lc
        order, proof = lc.pick(f, PARENT, k)
        proof.pop("bank_bytes")
        assert np.array_equal(order, original) and proof == info
    if results is None:
        return original.copy(), dict(info, parent_arm=PARENT, intervention=None)
    order, trace = results[arm]
    return order.copy(), dict(info, parent_arm=PARENT, intervention=None if arm == CHECK else arm, **trace)


def audit(root, frozen):
    from paired_context_verify import audit as check
    return check(root, frozen)
