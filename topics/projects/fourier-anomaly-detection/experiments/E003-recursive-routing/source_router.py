"""R76. Independent one-path merger selectors and certificates on the actual query."""
from __future__ import annotations

import numpy as np

from control import digest
from route_arms import row_signature
import source_penalty as core


N, K = 576, 192
MODES = {"r76_"+m: m for m in ("source", "peak", "target", "frozen", "rotate")}
ARMS = list(MODES)
PRIMARY, CHECK = ARMS[0], "r76_joint"
ALL = ARMS + [CHECK]
MODES[CHECK] = "joint"
INFO = ("mode", "maps_sha", "gram_sha", "a192_sha", "steps", "penalty", "metrics",
        "schedule_sha", "multiset_sha")


def needs(arm):
    if arm not in MODES:
        raise KeyError(arm)
    return (), ("merger",)


def offsets(a, order, mode, seed=None):
    """One entry per update that may affect a later choice. -1 is a non-scalar or inactive update."""
    if mode == "target":
        return np.full(K-1, -1., np.float32)
    if mode == "joint":
        return np.zeros(K-1, np.float32)
    if mode == "peak":
        return np.full(K-1, a.max(), np.float32)
    if mode == "frozen":
        x = np.full(K-1, -1., np.float32)
        x[0] = a.max()
        return x
    if mode == "source":
        return a[order[:-1]]
    assert mode == "rotate" and seed is not None and seed.shape == (K-1,)
    return np.concatenate([seed[:1], seed[96:], seed[1:96]])


def certify(a, d, order, mode, t, z, seed=None):
    """Reconstruct each selected cell's complete constraint set and both terminal objectives."""
    assert order.shape == (K,) and order.dtype == np.int64 and len(np.unique(order)) == K
    assert 0 <= order.min() <= order.max() < N and order[0] == a.argmax()
    update = offsets(a, order, mode, seed)
    assert np.array_equal(update, z["offset"])
    chosen = a[order]
    target = chosen[1:]
    # Rows are earlier pivots, columns are later winners. R12 uses G[p,i].
    prefix = np.arange(K-1)[:, None] <= np.arange(K-1)
    pair = d[np.ix_(order[:-1], order[1:])]
    nearest = np.where(prefix, pair, np.inf).min(0)
    active = prefix.copy()
    if mode == "frozen":
        active[1:] = False
    active_d = np.where(active, pair, np.inf).min(0)
    cost = pair - (target[None, :] if mode == "target" else update[:, None])
    cost[~active] = np.inf
    pos = cost.argmin(0)
    col = np.arange(K-1)
    value, distance = cost[pos, col], pair[pos, col]
    nearest_cost = np.where(pair == active_d, cost, np.inf).min(0)
    cap = (target > value).astype(np.int32) - (target < value).astype(np.int32)
    score = np.minimum(target, value)
    constrained = cap == 1
    farther = constrained & (distance > active_d)
    strict = farther & (value < nearest_cost)
    assert (value <= nearest_cost).all()
    arrays = dict(nearest=nearest, active_d=active_d, nearest_cost=nearest_cost,
                  source=order[pos], source_step=pos+1, source_d=distance,
                  proposal=value, cap=cap, score=score, farther=strict)
    for key, values in arrays.items():
        assert np.array_equal(z[key][1:], values), (mode, key)
    assert z["score"][0] == chosen[0] and np.all(np.diff(z["score"]) <= 0.)
    assert t["first_score"] == chosen[0] and t["last_score"] == score[-1]
    assert (t["a_lt_d"], t["a_eq_d"], t["a_gt_d"]) == tuple(int((cap == x).sum()) for x in (-1, 0, 1))
    assert t["farther"] == int(strict.sum())
    assert t["negative"] == int((score < 0).sum())
    assert t["nonpositive"] == int((z["score"] <= 0).sum())
    assert t["first_nonpositive"] == (K-t["nonpositive"]+1 if t["nonpositive"] else None)
    assert t["steps"] == (2 if mode == "frozen" else K) and t["source_steps"] == (K if mode == "rotate" else 0)
    assert t["discounted"] == int((score < np.minimum(target, active_d)).sum())
    # Last selected row is not an update in the decision trace. The common
    # J residual uses the full set of 192 and zero contribution on kept rows.
    left = np.ones(N, bool)
    left[order] = False
    selected_d = d[order][:, left]
    joint = np.minimum(a[left], selected_d.min(0))
    active_rows = 1 if mode == "frozen" else K-1
    off = a[left][None, :] if mode == "target" else update[:active_rows, None]
    final = np.minimum(a[left], (selected_d[:active_rows] - off).min(0))
    for key, values in (("final", final), ("joint_final", joint)):
        assert np.array_equal(z[key][left], values) and np.all(z[key][order] == 0)
    assert t["remaining_positive"] == int((final > 0).sum())
    assert t["joint_cost"] == float(joint.sum(dtype=np.float64))
    assert t["final_cost"] == float(final.sum(dtype=np.float64))
    assert t["final_sha"] == row_signature(z["final"])
    assert t["offset_sha"] == row_signature(a if mode == "target" else update)
    assert t["affected"] == int(z["affected"].sum())
    assert np.array_equal(z["discount"][1:], np.minimum(target, active_d).astype(float) - score)
    # Every metric below uses steps 2..192 except sums explicitly over A or the whole score.
    metrics = dict(selected_a=float(chosen.sum(dtype=np.float64)), total_a=float(a.sum(dtype=np.float64)),
                   last_a=float(chosen[-1]), score_sum=float(z["score"].sum(dtype=np.float64)),
                   own_j_lt=int((target < nearest).sum()), own_j_eq=int((target == nearest).sum()),
                   own_j_gt=int((target > nearest).sum()), active_j_lt=int((target < active_d).sum()),
                   active_j_eq=int((target == active_d).sum()), active_j_gt=int((target > active_d).sum()),
                   neg_first=K-t["negative"]+1 if t["negative"] else 0,
                   negative_a=float(target[score < 0].sum(dtype=np.float64)),
                   zero=int(t["nonpositive"]-t["negative"]),
                   farther_tie=int((farther & ~strict).sum()), farther_all=int((constrained & (distance > nearest)).sum()),
                   nearest_sum=float(nearest.sum(dtype=np.float64)), active_sum=float(active_d.sum(dtype=np.float64)),
                   source_sum=float(distance.sum(dtype=np.float64)),
                   strict_excess=float((distance[strict].astype(float)-active_d[strict]).sum()),
                   strict_advantage=float((nearest_cost[strict].astype(float)-value[strict]).sum()),
                   first_binds=int((constrained & (pos == 0)).sum()),
                   newest_binds=int((constrained & (pos == col)).sum()),
                   final_negative=int((final < 0).sum()))
    return metrics


def compute(a, gram):
    assert a.shape == (N,) and a.dtype == np.float32 and 0 <= a.min() <= a.max() <= 2
    assert gram.shape == (N, N) and gram.dtype == np.float32 and np.isfinite(gram).all()
    d = np.float32(1.) - np.clip(gram, -1., 1.)
    common = dict(maps_sha=row_signature(a), gram_sha=row_signature(gram),
                  a192_sha=row_signature(np.argsort(-a, kind="stable")[:K].astype(np.int64)))
    return dict(a=a, gram=gram, d=d, common=common, seed=None, parts={})


def evaluate(state, arm):
    mode = MODES[arm]
    a, gram = state["a"], state["gram"]
    if mode == "rotate" and state["seed"] is None:
        evaluate(state, PRIMARY)
    order, trace, arrays = core.trace(a, gram, K, mode)
    metrics = certify(a, state["d"], order, mode, trace, arrays, state["seed"])
    if mode == "source":
        state["seed"] = a[order[:-1]]
    schedule = a if mode == "target" else arrays["offset"]
    info = dict(state["common"], mode=mode, steps=trace["steps"], penalty=trace, metrics=metrics,
                schedule_sha=row_signature(schedule), multiset_sha=row_signature(np.sort(schedule)))
    info.update(trace_binding=digest(dict(order=order.tolist(), **info)), action=arm, branch="single", x=None)
    state["parts"][arm] = order, info, arrays
    return order, info


def independent(state):
    report = {}
    assert state["parts"].keys() == set(ALL)
    for arm, (order, info, arrays) in state["parts"].items():
        other, summary, replay = core.trace(state["a"], state["gram"], K, MODES[arm], oracle=True)
        assert np.array_equal(order, other) and summary == info["penalty"] and replay.keys() == arrays.keys()
        for key, value in arrays.items():
            assert np.array_equal(value, replay[key]), (arm, key)
        report[arm] = info["trace_binding"]
    return report


def pick(f, arm, k=K):
    needs(arm)
    if k != K:
        raise ValueError("R76 budget")
    if not hasattr(f, "_r76"):
        f._r76 = f.p, f.bank, f.p.query, compute(f.a.cpu().numpy(), f.gram)
    p, bank, q, state = f._r76
    assert p is f.p and bank is f.bank and q is p.query
    if arm == CHECK:
        for a in ARMS:
            if a not in state["parts"]:
                evaluate(state, a)
    order, info = evaluate(state, arm)
    if arm == CHECK:
        info = dict(info, oracle=independent(state))
    return order.copy(), info


def audit(root, frozen):
    from source_verify import audit as verify
    return verify(root, frozen)
