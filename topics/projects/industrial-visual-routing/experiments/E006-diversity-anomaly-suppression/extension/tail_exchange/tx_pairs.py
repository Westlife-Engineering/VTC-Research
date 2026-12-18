"""Exchange equal-sized H portions of L/U groups within a product and rank bin."""

from collections import defaultdict

import numpy as np


STRATEGIES = ("near", "far", "random")
DOSES = ("1/8", "1/4", "1/2", "all")
DOSE_DIVISORS = np.array([8, 4, 2, 1])
AUDIT_DOSES = ("changed_1_8", "changed_1_4", "changed_1_2", "changed_all")


def _candidate_sequences(distance, anchors, candidates):
    """Pick the first unused nearest, farthest or random candidate in each draw."""
    draws, pair_count = anchors.shape
    draw_indices = np.arange(draws)
    selected = np.empty((len(STRATEGIES), draws, pair_count), dtype=np.intp)
    selected[2] = candidates[:, :pair_count]
    near_used = np.zeros(candidates.shape, dtype=bool)
    far_used = np.zeros(candidates.shape, dtype=bool)

    for pair, anchor in enumerate(anchors.T):
        # The common candidate permutation breaks ties in both arg reductions.
        differences = distance[anchor[:, None], candidates]
        nearest = np.where(near_used, np.inf, differences).argmin(axis=1)
        farthest = np.where(far_used, -np.inf, differences).argmax(axis=1)
        selected[0, :, pair] = candidates[draw_indices, nearest]
        selected[1, :, pair] = candidates[draw_indices, farthest]
        near_used[draw_indices, nearest] = True
        far_used[draw_indices, farthest] = True

    return selected


def assignments(rows, h, actual, risk, draws, seed, extra=None):
    """Return U masks, match diagnostics and stratum audits for one split.

    Routes are indexed by strategy, dose, draw and cohort row. Diagnostic arrays
    omit the cohort axis. Changed images count both directions of each exchange.
    Each pair contributes its absolute group-max risk difference once per
    exchanged image on either one of its sides. Distance is zero without pairs.
    Audit dose counts are changed images in one draw for one stratum and apply
    to every draw and strategy. A single-sided stratum has an empty anchor side.
    """
    if h.shape != (len(rows),) or h.dtype != np.bool_:
        raise ValueError("H must be a boolean mask in cohort order")
    if actual.shape != h.shape or actual.dtype != np.bool_ or np.any(actual & ~h):
        raise ValueError("U must be a boolean subset of H in cohort order")
    if risk.shape != h.shape or risk.dtype != np.float64 or not np.isfinite(risk[h]).all():
        raise ValueError("H risk must be finite FP64 in cohort order")
    if extra is not None and (extra.shape != h.shape or not np.issubdtype(extra.dtype, np.integer)):
        raise ValueError("Extra strata must be integer bins in cohort order")
    if not isinstance(draws, (int, np.integer)) or draws < 1:
        raise ValueError("Draw count must be a positive integer")
    if not isinstance(seed, np.random.SeedSequence):
        raise ValueError("Seed must be a NumPy SeedSequence")

    groups = defaultdict(list)
    for index in np.flatnonzero(h):
        row = rows[index]
        groups[row["category"], row["group_id"]].append(index)

    strata = defaultdict(lambda: ([], []))
    for (product, group_id), indices in sorted(groups.items()):
        in_u = actual[indices[0]]
        if not np.all(actual[indices] == in_u):
            raise ValueError(f"U splits the H portion of group {product}/{group_id}")
        extra_bin = None
        if extra is not None:
            extra_bin = int(extra[indices[0]])
            if not np.all(extra[indices] == extra_bin):
                raise ValueError(f"Extra strata split the H portion of group {product}/{group_id}")
        strata[product, len(indices), extra_bin][int(in_u)].append(indices)

    diag_shape = (len(STRATEGIES), len(DOSES), draws)
    routes = np.broadcast_to(actual, (*diag_shape, h.size)).copy()
    distance_sum = np.zeros(diag_shape)
    paired_images = np.zeros(len(DOSES), dtype=np.int64)
    audit = []
    rng = np.random.default_rng(seed)
    for (product, size, extra_bin), (lower, upper) in sorted(strata.items()):
        anchor_in_u = len(upper) < len(lower)
        anchor_groups, candidate_groups = (upper, lower) if anchor_in_u else (lower, upper)
        pair_count = len(anchor_groups)
        prefixes = (pair_count + DOSE_DIVISORS - 1) // DOSE_DIVISORS
        images = size * prefixes
        paired_images += images
        record = dict(product=product, size=size, extra=extra_bin,
                      H_groups=len(lower) + len(upper), U_groups=len(upper),
                      anchor_side="U" if anchor_in_u else "L")
        record.update(zip(AUDIT_DOSES, map(int, 2 * images)))
        audit.append(record)
        if pair_count == 0:
            continue

        anchor_groups = np.asarray(anchor_groups)
        candidate_groups = np.asarray(candidate_groups)
        anchor_risk = risk[anchor_groups].max(axis=1)
        candidate_risk = risk[candidate_groups].max(axis=1)
        distance = np.abs(anchor_risk[:, None] - candidate_risk)
        if not np.isfinite(distance).all():
            raise ValueError(f"Group risk distance is non-finite in product {product}")

        anchors = rng.permuted(np.broadcast_to(np.arange(pair_count), (draws, pair_count)), axis=1)
        candidate_count = len(candidate_groups)
        candidates = rng.permuted(
            np.broadcast_to(np.arange(candidate_count), (draws, candidate_count)), axis=1
        )
        selected = _candidate_sequences(distance, anchors, candidates)
        draw_indices = np.arange(draws)[:, None, None]
        anchor_rows = anchor_groups[anchors]
        candidate_rows = candidate_groups[selected]
        for dose, prefix in enumerate(prefixes):
            routes[:, dose, draw_indices, anchor_rows[:, :prefix]] = not anchor_in_u
            for strategy in range(len(STRATEGIES)):
                routes[strategy, dose, draw_indices, candidate_rows[strategy, :, :prefix]] = anchor_in_u

        totals = distance[anchors, selected].cumsum(axis=-1)
        distance_sum += size * totals[..., prefixes - 1].transpose(0, 2, 1)

    denominator = paired_images[None, :, None]
    distance = np.divide(
        distance_sum, denominator, out=np.zeros_like(distance_sum), where=denominator != 0
    )
    changed = np.broadcast_to(2 * denominator, diag_shape).copy()
    return routes, {"changed": changed, "distance": distance}, audit
