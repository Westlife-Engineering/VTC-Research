"""D77. Vary coverage only through tie resolution at D74's per-image vote cutoffs."""
from __future__ import annotations

import operator

import numpy as np


METHODS = ("origin", "reverse", "rescue", "redundant")
K = 10


def _integer(value):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("boolean budget or cell count")
    return operator.index(value)


def _graph(full, votes):
    """CSR reverse map from original reference row to its voting query cells."""
    offsets = np.empty(len(votes) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(votes, out=offsets[1:])
    query = np.argsort(full.ravel(), kind="stable") // K
    return offsets, query


def _greedy(full, boundary, take, initial, graph, maximize):
    """Return the actual greedy order and dynamic gains, for independent step checks."""
    total = len(full)
    cells = total // len(take)
    start, query = graph
    zero = initial.copy()
    left = take.copy()
    # Decrementing disabled entries is harmless. Even after total decrements
    # the high sentinel remains larger than every legitimate gain.
    disabled = -1 if maximize else 2*total + 1
    best = np.argmax if maximize else np.argmin
    gain = np.bincount(full[zero].ravel(), minlength=total)
    gain[~boundary] = disabled
    order = np.empty(int(left.sum()), dtype=np.int64)
    increments = np.empty_like(order)
    for t in range(len(order)):
        # Positions are the original row numbers. First extremum resolves a tie.
        i = int(best(gain))
        donor = i // cells
        hits = query[start[i]:start[i+1]]
        fresh = hits[zero[hits]]
        assert left[donor] > 0 and boundary[i] and len(fresh) == gain[i]
        order[t], increments[t] = i, len(fresh)
        if len(fresh):
            zero[fresh] = False
            # Two newly covered cells may both have voted for the same row.
            np.subtract.at(gain, full[fresh], 1)
        left[donor] -= 1
        if left[donor]:
            gain[i] = disabled
        else:
            gain[donor*cells:(donor+1)*cells] = disabled
    assert not left.any() and increments.sum() == initial.sum() - zero.sum()
    return order, increments


def choose(full, ids, cells, budget):
    """Return method -> {positions: ascending int64, diagnostic: JSON-compatible dict}.

    full[j] is the original leave-whole-image-out top ten for support row j.
    No similarity, query split, downstream score or mask is needed.
    """
    cells, budget = _integer(cells), _integer(budget)
    n = len(ids)
    total = n*cells
    if (n < 2 or len(set(ids)) != n or cells < 1 or total-cells < K
            or not 0 < budget <= total or budget % n):
        raise ValueError("invalid support identities, dimensions or equal budget")
    if (not isinstance(full, np.ndarray) or full.dtype != np.int32
            or full.shape != (total, K) or full.min() < 0 or full.max() >= total):
        raise ValueError("expected bounded int32 support row identities [n*cells,10]")
    if np.any(full // cells == np.arange(total)[:, None] // cells):
        raise ValueError("self-image reference")
    if np.any(np.diff(np.sort(full, axis=1), axis=1) == 0):
        raise ValueError("duplicate reference in a support query")

    quota = budget // n
    votes = np.bincount(full.ravel(), minlength=total)
    per_image = votes.reshape(n, cells)
    top = np.sort(per_image, axis=1)[:, -quota:]
    cuts = top[:, :1]
    strict, tied = per_image > cuts, per_image == cuts
    take = quota - strict.sum(axis=1)
    width = tied.sum(axis=1)
    assert np.all((0 < take) & (take <= width))
    boundary = tied.ravel()
    fixed = strict.ravel()
    initial = ~fixed[full].any(axis=1)
    coverable = initial & boundary[full].any(axis=1)
    graph = _graph(full, votes)
    ambiguous = take < width
    groups = [dict(donor=i, cut=int(cuts[i, 0]), strict=int(strict[i].sum()),
                   tied=int(width[i]), take=int(take[i]), retained=int(top[i].sum()))
              for i in range(n)]
    common = dict(rows=total, slots=total*K, budget=budget, quota=quota,
                  strict_rows=int(fixed.sum()), boundary_rows=int(width.sum()),
                  boundary_selected=int(take.sum()), boundary_ambiguous=int(ambiguous.sum()),
                  max_changed=int(np.minimum(take, width-take).sum()),
                  initial_zero=int(initial.sum()), coverable_zero=int(coverable.sum()),
                  unavoidable_zero=int((initial & ~coverable).sum()))
    plans = {}
    origin = None
    for method in METHODS:
        kept = fixed.copy()
        if method in ("origin", "reverse"):
            scan = tied if method == "origin" else tied[:, ::-1]
            inside = scan & (np.cumsum(scan, axis=1) <= take[:, None])
            kept |= (inside if method == "origin" else inside[:, ::-1]).ravel()
        else:
            chosen, increments = _greedy(full, boundary, take, initial, graph, method == "rescue")
            kept[chosen] = True
        pos = np.flatnonzero(kept).astype(np.int64, copy=False)
        if origin is None:
            origin = kept.copy()
        changed = int((origin & ~kept).sum())
        assert changed <= common["max_changed"]
        assert pos.shape == (budget,) and np.all(kept.reshape(n, cells).sum(1) == quota)
        assert not np.any(kept & ~(fixed | boundary)) and np.all(kept[fixed])
        assert np.array_equal((kept & boundary).reshape(n, cells).sum(1), take)
        # Verify the whole per-donor vote multiset, not only the pooled optimum.
        assert np.array_equal(np.sort(votes[pos].reshape(n, quota), axis=1), top)
        hits = kept[full].sum(axis=1)
        hist = np.bincount(hits, minlength=K+1)
        retained, missing = int(hits.sum()), int(hist[0])
        covered = common["initial_zero"] - missing
        assert retained == int(top.sum()) == int(votes[pos].sum())
        assert 0 <= covered <= common["coverable_zero"]
        if method in ("rescue", "redundant"):
            assert covered == int(increments.sum())
        if method == "reverse":
            assert changed == common["max_changed"]
        diag = dict(common, groups=[x.copy() for x in groups], changed_vs_origin=changed,
                    retained=retained, none_ten=missing, all_ten=int(hist[K]),
                    covered_zero=covered, hist=hist.tolist())
        plans[method] = dict(positions=pos, diagnostic=diag)
    return plans
