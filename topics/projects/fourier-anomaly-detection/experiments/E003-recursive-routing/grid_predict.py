"""R82. Greedy absolute prediction error using only the original distances and coordinates."""
from __future__ import annotations

from hashlib import sha256
import operator

import numpy as np


N, K, SIDE = 576, 192, 24
GRID, BLIND, GRID_FROZEN, BLIND_FROZEN, LEAST, GRAM = ARMS = [
    "r82_grid", "r82_blind", "r82_grid_frozen", "r82_blind_frozen", "r82_least", "r82_gram"]
CHECK = "r82_a192"
ALL = [CHECK, *ARMS]
FROZEN = {GRID_FROZEN: 2, BLIND_FROZEN: 2, LEAST: 1}
PERM = np.random.default_rng(42).permutation(N)
PERM.flags.writeable = False


def _grid(locations):
    y, x = divmod(locations.astype(np.int16), SIDE)
    d = (y[:, None]-y)**2 + (x[:, None]-x)**2
    d.flags.writeable = False
    return d


REAL = _grid(np.arange(N))
BLIND_GRID = _grid(PERM)


def needs(arm):
    if arm not in ALL:
        raise KeyError(arm)
    return (), ("merger",)


def _sha(*arrays):
    h = sha256()
    for x in arrays:
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


def _geometry(arm, gram):
    if arm != GRAM:
        return BLIND_GRID if arm in (BLIND, BLIND_FROZEN) else REAL
    gram = np.asarray(gram)
    if gram.shape != (N, N) or gram.dtype != np.float32 or not np.isfinite(gram).all():
        raise ValueError("r82_gram requires a finite raw FP32 Gram")
    return np.float32(1)-np.clip(gram, np.float32(-1), np.float32(1))


def terminal(x, order):
    """All methods use every selected cell in priority order on the original grid."""
    left = np.ones(N, bool)
    left[order] = False
    ids = np.flatnonzero(left)
    rows = REAL[np.ix_(order, ids)]
    earliest = rows.argmin(axis=0)
    d2 = rows[earliest, np.arange(len(ids))].astype(np.float64)
    error = np.abs(x[ids]-x[order[earliest]])
    return dict(remaining=len(ids), mean_abs=float(error.mean()) if ids.size else 0.,
                max_abs=float(error.max(initial=0.)), exact=int(np.count_nonzero(error == 0)),
                mean_distance=float(np.sqrt(d2).mean()) if ids.size else 0.,
                mean_squared_distance=float(d2.mean()) if ids.size else 0.,
                selected_a=float(x[order].sum()), selected_min=float(x[order].min()))


def _choose(x, d, k, limit):
    order = np.empty(k, np.int64)
    source = np.full(k, -1, np.int64)
    scores = np.empty(k, np.float64)
    ties, changed = np.zeros((2, k), np.int64)
    available = np.ones(N, bool)
    owners = np.empty(N, np.int64)
    best = np.empty(N, d.dtype)
    error = x.copy()
    for t in range(min(k, limit)):
        p = order[t] = error.argmax()
        if t:
            source[t] = owners[p]
        scores[t] = error[p]
        ties[t] = np.count_nonzero(error == error[p])
        available[p] = False
        if t == k-1:
            break
        if not t:
            owners.fill(p)
            best[:] = d[p]
            changed[t] = N-1
        else:
            # Equal distances leave the earlier center in place.
            swap = (d[p] < best) & available
            changed[t] = np.count_nonzero(swap)
            np.copyto(best, d[p], where=swap)
            owners[swap] = p
        error = np.abs(x-x[owners])
        error[~available] = -1.
    if k > limit:
        # The first limit centers fix the scores. Stable sorting is exact on original indices.
        ranking = np.argsort(-error, kind="stable")
        tail = ranking[:k-limit]
        order[limit:] = tail
        source[limit:] = owners[tail]
        scores[limit:] = error[tail]
        ties[limit:] = np.searchsorted(-error[ranking], -error[tail], side="right")-np.arange(len(tail))
    return order, source, scores, ties, changed


def _winner_checks(x, d, order, source, scores, limit):
    # Independent distances among selected cells. Row p, column i, never transposed.
    k = len(order)
    t = np.arange(k)
    mask = t[:, None] < np.minimum(limit, t)[None, :]
    candidates = np.where(mask, d[np.ix_(order, order)], np.inf)
    actual = candidates.argmin(axis=0)[1:]
    assert np.array_equal(source[1:], order[actual])
    assert np.array_equal(scores[1:], np.abs(x[order[1:]]-x[source[1:]]))
    assert source[0] == -1 and order[0] == x.argmax() and scores[0] == x.max()
    if k > 1:
        other = x.copy()
        other[order[0]] = np.inf
        assert order[1] == other.argmin()
    equal = (candidates[:, 1:] == candidates.min(axis=0)[None, 1:]).sum(axis=0)
    return int(np.count_nonzero(equal > 1))


def select(a, arm, k=K, *, gram=None, verify=False):
    """Return int64 priority order and JSON diagnostics. Only r82_gram inspects gram."""
    needs(arm)
    a = np.asarray(a)
    if isinstance(k, (bool, np.bool_)):
        raise ValueError("boolean budget")
    k = operator.index(k)
    if (a.shape != (N,) or a.dtype != np.float32 or not 0 <= a.min() <= a.max() <= 2
            or not 1 <= k <= N):
        raise ValueError("expected finite FP32 A[576] in [0,2] and a valid budget")
    x = a.astype(np.float64)
    info = dict(action=arm, branch="single", x=None, maps_sha=_sha(a))
    if arm == CHECK:
        return np.argsort(-x, kind="stable")[:k], dict(info, steps=0)
    d = _geometry(arm, gram)
    if arm == GRAM:
        info["gram_sha"] = _sha(gram)
    limit = FROZEN.get(arm, k)
    order, source, scores, ties, changed = _choose(x, d, k, limit)
    assert len(np.unique(order)) == k and (ties > 0).all()
    distance_ties = _winner_checks(x, d, order, source, scores, limit)
    metrics = terminal(x, order)
    metrics.update(updates=min(k-1, limit), reassignments=int(changed[1:].sum()),
                   changed_steps=int(np.count_nonzero(changed[1:])), first_ties=int(ties[0]),
                   tie_steps=int(np.count_nonzero(ties[1:] > 1)), distance_ties=distance_ties,
                   zero_steps=int(np.count_nonzero(scores[1:] == 0)),
                   increases=int(np.count_nonzero(np.diff(scores[1:]) > 0)),
                   last_error=float(scores[-1]) if k > 1 else 0.)
    if verify:
        from grid_predict_verify import verify_prefix
        verify_prefix(a, arm, gram, order, source, scores, ties, changed, metrics)
    info.update(steps=min(k, limit+1), metrics=metrics,
                trace_sha=_sha(order, source, scores, ties, changed))
    return order, info


def pick(f, arm, k=K):
    needs(arm)
    if k != K:
        raise ValueError("R82 budget")
    if not hasattr(f, "_r82"):
        f._r82 = f.p, f.p.query, f.bank, f.a.cpu().numpy(), arm == CHECK
    p, query, bank, a, verify = f._r82
    assert p is f.p and query is f.p.query and bank is f.bank and (arm != CHECK or verify)
    order, info = select(a, arm, k, gram=f.gram if arm == GRAM else None, verify=verify)
    if arm == GRID:
        info["a_hex"] = a.tobytes().hex()
    return order, info


def audit(root, frozen):
    from grid_predict_verify import audit as check
    return check(root, frozen)
