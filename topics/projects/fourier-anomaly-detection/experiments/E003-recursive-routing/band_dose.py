"""R43. Jointly draw two equally sized, within-bin replacements for one image."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np


PARENT = "c18_p_j"
CHECK = "r43_identity"
BOTTOM, TOP, BOTH = ARMS = ["r43_bottom", "r43_top", "r43_both"]
ALL = [CHECK, *ARMS]
TRACE = ("capacity_bottom", "capacity_top", "m", "swap_bottom", "swap_top", "swaps",
         "mean_a_before", "mean_a_after", "delta_a_bottom", "delta_a_top",
         "pair_sha", "parent_order_sha")
SEED = 42
K = 192


def _rng(image, stage, index):
    key = f"{SEED}/r43/{image}/{stage}/{index}".encode("ascii")
    seed = int.from_bytes(hashlib.sha256(key).digest(), "big")
    return np.random.Generator(np.random.PCG64(seed))


def _sha(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<i8").tobytes()).hexdigest()


@dataclass(frozen=True)
class _Plan:
    order: np.ndarray
    a: np.ndarray
    bins: np.ndarray
    pairs: np.ndarray
    capacity: tuple[int, int]
    branch: str


def _plan(order, merger_a, visual_hash, branch):
    order = np.asarray(order)
    a = np.asarray(merger_a)
    if (order.shape != (K,) or order.dtype.kind not in "iu" or order.min() < 0
            or order.max() >= 576 or len(np.unique(order)) != K):
        raise ValueError("expected 192 distinct integer coordinates in [0,576)")
    if a.dtype != np.float32 or a.shape != (576,) or not (0 <= a.min() and a.max() <= 2):
        raise ValueError("expected 576 finite FP32 merger distances in [0,2]")
    if (branch not in ("L", "H") or not isinstance(visual_hash, str) or len(visual_hash) != 64
            or any(c not in "0123456789abcdef" for c in visual_hash)):
        raise ValueError("invalid branch or visual SHA256")
    order = order.astype(np.int64, copy=True)
    a = a.copy()
    bands = np.argsort(a, kind="stable").reshape(24, 24)
    bins = np.empty(576, dtype=np.int64)
    bins[bands] = np.arange(24)[:, None]
    slot = np.full(576, -1, dtype=np.int64)
    slot[order] = np.arange(K)
    pool = [[], []]
    for b, cells in enumerate(bands):
        active = slot[cells] >= 0
        rng = _rng(visual_hash, "bin", b)
        keep = rng.permutation(cells[active])
        spare = rng.permutation(cells[~active])
        # zip truncates to min(k_b,24-k_b). Neither endpoint can be used twice.
        pool[b // 12].extend(zip(keep, spare))
    capacity = len(pool[0]), len(pool[1])
    m = min(capacity)
    pairs = np.empty((2, m, 2), dtype=np.int64)
    for half, candidates in enumerate(pool):
        take = _rng(visual_hash, "half", half).permutation(len(candidates))[:m]
        pairs[half] = np.asarray(candidates, dtype=np.int64).reshape(-1, 2)[take]
    return _Plan(order, a, bins, pairs, capacity, branch)


def _apply(plan, arm):
    if arm not in ALL:
        raise KeyError(arm)
    old, a, pairs = plan.order, plan.a, plan.pairs
    m = pairs.shape[1]
    replace = np.arange(576, dtype=np.int64)
    counts, deltas = [0, 0], [0., 0.]
    for half, mode in enumerate((BOTTOM, TOP)):
        if plan.branch != "L" or arm not in (mode, BOTH):
            continue
        src, dst = pairs[half].T
        assert np.all(plan.bins[src] // 12 == half)
        replace[src] = dst
        counts[half] = m
        deltas[half] = float((a[dst].astype(np.float64) - a[src]).sum() / K)
    new = replace[old]
    # Each changed priority slot must replace one distinct original LM row.
    changed = int(np.count_nonzero(old != new))
    assert changed == sum(counts) == K - np.intersect1d(old, new).size
    assert len(np.unique(new)) == K and np.array_equal(plan.bins[old], plan.bins[new])
    before = float(a[old].mean(dtype=np.float64))
    after = float(a[new].mean(dtype=np.float64))
    assert abs(after - before - sum(deltas)) <= 1.e-12
    trace = dict(capacity_bottom=plan.capacity[0], capacity_top=plan.capacity[1], m=m,
                 swap_bottom=counts[0], swap_top=counts[1], swaps=changed,
                 mean_a_before=before, mean_a_after=after,
                 delta_a_bottom=deltas[0], delta_a_top=deltas[1],
                 pair_sha=_sha(pairs), parent_order_sha=_sha(old))
    assert tuple(trace) == TRACE
    return new, trace


def select(order, merger_a, visual_hash, branch, arm):
    """CPU witness. No sample ID, outcome, paths, other images or GPU imports."""
    return _apply(_plan(order, merger_a, visual_hash, branch), arm)


def needs(arm):
    if arm not in ALL:
        raise KeyError(arm)
    import live_cuts as lc
    return lc.needs(PARENT)


def _parent(f, k):
    """Use the R19 executor on this image's Fields, including verified cached maps."""
    import live_cuts as lc
    from route_arms import row_signature
    from runio import sha_tensor

    fit, _ = lc._fit(f.bank, lc.NO_MEAN)
    order, info = lc._execute(f, PARENT, fit, k, True)
    # Physical transfers differ between a fresh tower and prompt-cache replay.
    info.pop("bank_bytes")
    a = f.a.cpu().numpy()
    assert info["merger_sha"] == row_signature(a)
    assert info["gate_arm"] == lc.NO_MEAN and info["steps"] == K
    assert info["action"] == (lc.bg.old.LOW_FIXED if info["branch"] == "L" else lc.JOINT)
    plan = _plan(order, a, sha_tensor(f.p.query), info["branch"])
    return f.p, f.p.query, f.bank, plan, info


def pick(f, arm, k=K):
    """Share only the current worker image's gate, mother order and paired draws."""
    needs(arm)
    if k != K:
        raise ValueError("R43 requires 192 rows")
    if not hasattr(f, "_r43"):
        f._r43 = _parent(f, k)
    prompt, query, bank, plan, info = f._r43
    if prompt is not f.p or query is not f.p.query or bank is not f.bank:
        raise ValueError("R43 state crossed a query boundary")
    if arm == CHECK:
        # Small, uncached waves independently recompute through the original R19 host.
        import live_cuts as lc
        original, proof = lc.pick(f, PARENT, k)
        proof.pop("bank_bytes")
        assert np.array_equal(original, plan.order) and proof == info
    order, trace = _apply(plan, arm)
    return order, dict(info, parent_arm=PARENT, **trace)


def audit(root, frozen):
    from band_dose_verify import audit as check
    return check(root, frozen)
