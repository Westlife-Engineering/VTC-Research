"""C4. Shuffle labels jointly within each product and camera, keeping S10 edges fixed."""
from itertools import combinations
from numbers import Integral

import numpy as np


def _design(groups, edges, classes):
    """Keep all four items per group, including items with no usable S10 edge."""
    owners, index, labels, blocks = {}, {}, [], []
    for group in sorted(groups):
        members = groups[group]
        if not isinstance(group, tuple) or len(group) != 2 or len(members) != 4:
            raise ValueError(f"expected four items in (product, camera) group {group!r}")
        start = len(labels)
        for item in sorted(members):
            if item in owners:
                raise ValueError(f"duplicate pair_id {item!r}")
            owners[item] = group
            label = members[item]
            if label is None and classes == 4:
                continue
            if isinstance(label, bool) or not isinstance(label, Integral) or not 0 <= label < classes:
                raise ValueError(f"invalid label for {item!r}")
            index[item] = len(labels)
            labels.append(label)
        blocks.append(slice(start, len(labels)))

    seen, endpoints = set(), []
    for i, j in edges:
        if i not in index or j not in index:
            raise ValueError(f"unknown item or missing question on {(i, j)}")
        if i >= j or owners[i] != owners[j] or (i, j) in seen:
            raise ValueError(f"invalid or repeated edge {(i, j)}")
        seen.add((i, j))
        endpoints.append((index[i], index[j]))
    if not endpoints:
        raise ValueError("empty edge set")
    return np.asarray(labels, dtype=np.int8), blocks, np.asarray(endpoints).T


def _edge_units(scores):
    """Tabulate 8*E(W) for every ordered pair of labels on each edge.

    W = (1 + sign(F))/2 includes half ties. Its constant cancels in
    (rt - t) - (rp - p). Sum the signed contrasts over two menus and
    two directions, reversing the label order on the second direction.
    """
    k, c = scores.shape[2], scores.shape[-1]
    table = np.zeros((k, c, c, 2, 2), dtype=np.int8)
    with np.errstate(over="raise", invalid="raise"):
        for a, b in combinations(range(c), 2):
            # Subtract class scores within V and N before subtracting sides.
            margin = scores[..., a] - scores[..., b]
            signs = np.sign(margin[..., 0] - margin[..., 1]).astype(np.int8)
            t, rt, p, rp = np.moveaxis(signs, -1, 0)
            effect = (rt - t) - (rp - p)
            units = (effect[..., 0, :] - effect[..., 1, :]).sum(axis=-1)
            table[:, a, b] = np.moveaxis(units, -1, 0)
            table[:, b, a] = -table[:, a, b]
    return table


def run(groups, edges, scores, *, draws=4000, seed=42):
    """Return the observed E(W) and one-sided null diagnostic for one question.

    scores is float64 [ad/qwen, R1/R2, edge, left/right, base/shift,
    t/rt/p/rp, V/N, class]. Both menu orders use the same semantic class
    indices as groups[(product, camera)][pair_id]. Supply every eligible
    edge, including same-label edges. The caller verifies the S10 inventory.
    Null quantiles and edge counts summarize only nonempty permutations.
    """
    if not isinstance(draws, Integral) or isinstance(draws, bool) or draws <= 0:
        raise ValueError("draws must be a positive integer")
    if (not isinstance(scores, np.ndarray) or scores.dtype != np.float64 or
            scores.shape[:-1] != (2, 2, len(edges), 2, 2, 4, 2) or
            scores.shape[-1] not in (4, 8) or not np.isfinite(scores).all()):
        raise ValueError("invalid C4 scores")
    labels, blocks, (i, j) = _design(groups, edges, scores.shape[-1])
    rng = np.random.default_rng(seed)
    assigned = np.tile(labels, (draws + 1, 1))
    for block in blocks:
        # Row zero is the observation. Each remaining row gets an independent
        # uniform permutation of the present items in this group.
        part = assigned[1:, block]
        if part.shape[1] > 1:
            rng.permuted(part, axis=1, out=part)

    a, b = assigned[:, i], assigned[:, j]
    counts = (a != b).sum(axis=1)
    if not counts[0]:
        raise ValueError("no observed different-label edges")
    # Same labels contribute zero units and are excluded from the denominator.
    units = _edge_units(scores)[np.arange(len(edges)), a, b].sum(axis=1)
    keep = counts > 0
    observed, null = units[0], units[1:][keep[1:]]
    n, sizes = int(counts[0]), counts[1:][keep[1:]]
    valid = len(sizes)
    summary = dict(n=n, draws=valid, requested_draws=int(draws), seed=int(seed),
                   edges_min=int(sizes.min()) if valid else None,
                   edges_max=int(sizes.max()) if valid else None)
    rows = []
    for m, model in enumerate(("ad", "qwen")):
        for s, support in enumerate(("R1", "R2")):
            actual = int(observed[m, s])
            simulated = null[:, m, s]
            # Cross-multiply integers so exact ties always enter the upper tail.
            ge = int(np.count_nonzero(simulated * n >= actual * sizes))
            values = simulated / (8 * sizes)
            lo, hi = map(float, np.quantile(values, (.025, .975))) if valid else (None, None)
            rows.append(dict(model=model, support=support, value=actual / (8 * n),
                             p=(ge + 1) / (valid + 1) if valid else None, ge=ge,
                             null_mean=float(values.mean()) if valid else None,
                             null_lo=lo, null_hi=hi, **summary))
    return rows
