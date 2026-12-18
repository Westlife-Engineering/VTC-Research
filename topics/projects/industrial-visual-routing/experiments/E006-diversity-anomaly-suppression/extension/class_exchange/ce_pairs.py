"""P28e single-image KSDD2 test exchanges in P28d strategy and dose order."""

from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tail_exchange"))
from tx_pairs import DOSES, DOSE_DIVISORS, STRATEGIES, _candidate_sequences


RULES = ("free", "target", "normal", "micro", "other", "positive", "all", "same_volume")
CLASS_RULES = ("normal", "micro", "other")
STRICT_STREAM = 0x50323845  # ASCII "P28E" appended to the P28d test spawn key.


def _targeted_sequences(distance, anchors, candidates, labels):
    """Replay the random arm's per-anchor candidate class in all three arms."""
    draws, pair_count = anchors.shape
    draw_at = np.arange(draws)
    selected = np.empty((len(STRATEGIES), draws, pair_count), dtype=np.intp)
    choices = np.empty_like(selected)
    available = np.ones((len(STRATEGIES), *candidates.shape), dtype=bool)
    candidate_labels = labels[candidates]
    for pair, anchor in enumerate(anchors.T):
        allowed = available & (candidate_labels == candidate_labels[:, pair, None])
        choices[..., pair] = allowed.sum(axis=-1)
        differences = distance[anchor[:, None], candidates]
        positions = (
            np.where(allowed[0], differences, np.inf).argmin(axis=1),
            np.where(allowed[1], differences, -np.inf).argmax(axis=1),
            pair,
        )
        for strategy, position in enumerate(positions):
            selected[strategy, :, pair] = candidates[draw_at, position]
            available[strategy, draw_at, position] = False
    return selected, choices


def _prefixes(pair_count):
    return (pair_count + DOSE_DIVISORS - 1) // DOSE_DIVISORS


def _permutations(rng, values, draws):
    return rng.permuted(np.broadcast_to(values, (draws, len(values))), axis=1)


def _record(routes, diag, side, anchor_rows, candidate_rows, metrics, prefixes):
    """Place nested prefixes and accumulate pair counts and metric sums."""
    draw_at = np.arange(anchor_rows.shape[0])[:, None]
    for dose, prefix in enumerate(prefixes):
        routes[:, dose, draw_at, anchor_rows[:, :prefix]] = not side
        for strategy, selected in enumerate(candidate_rows):
            routes[strategy, dose, draw_at, selected[:, :prefix]] = side
    diag["changed"] += 2 * prefixes[None, :, None]
    for name, values in metrics.items():
        totals = values.cumsum(axis=-1)[..., prefixes - 1].swapaxes(-2, -1)
        diag[name] += totals


def _free_choices(anchors, candidates):
    return candidates.shape[1] - np.arange(anchors.shape[1])


def _pack_pairs(sides, side, distance, anchors, selected, choices):
    return (
        side,
        sides[side][anchors],
        sides[1 - side][selected],
        {
            "distance": distance[anchors, selected],
            "choices": np.broadcast_to(choices, selected.shape),
            "same": selected == selected[2],
        },
    )


def _strict_exchange(result, sides, labels, distance, draws, rngs):
    class_counts = np.stack([np.bincount(y, minlength=3) for y in labels])
    pair_counts = class_counts.min(axis=0)
    active = pair_counts > 0
    # As in P28d, the smaller side supplies anchors and L wins a size tie.
    upper_anchors = class_counts[1] < class_counts[0]
    anchor_classes = (np.flatnonzero(active & ~upper_anchors),
                      np.flatnonzero(active & upper_anchors))
    anchor_masks = tuple(np.isin(y, classes) for y, classes in zip(labels, anchor_classes))
    for side, classes in enumerate(anchor_classes):
        if not classes.size:
            continue
        opposite = 1 - side
        difference = distance if side == 0 else distance.T
        anchors = _permutations(rngs[side], np.flatnonzero(anchor_masks[side]), draws)
        # Reserve every strict anchor before admitting cross-class candidates.
        candidates = _permutations(rngs[side], np.flatnonzero(~anchor_masks[opposite]), draws)
        anchor_labels = labels[side][anchors]
        candidate_labels = labels[opposite][candidates]
        first_dose = np.empty_like(anchors)
        relaxed_prefixes = np.zeros_like(DOSE_DIVISORS)
        for label in classes:
            count = pair_counts[label]
            prefixes = _prefixes(count)
            relaxed_prefixes += prefixes
            in_class = anchor_labels == label
            class_anchors = anchors[in_class].reshape(draws, count)
            width = class_counts[opposite, label]
            class_candidates = candidates[candidate_labels == label].reshape(draws, width)
            selected = _candidate_sequences(difference, class_anchors, class_candidates)
            choices = _free_choices(class_anchors, class_candidates)
            pairs = _pack_pairs(sides, side, difference, class_anchors, selected, choices)
            rules = (CLASS_RULES[label], "all") if label == 0 else (CLASS_RULES[label], "all", "positive")
            for rule in rules:
                _record(*result[rule], *pairs, prefixes)

            # Match the strict per-class anchor prefixes at every dose. Within
            # each dose increment, that direction's common random order breaks ties.
            steps = np.searchsorted(prefixes, np.arange(count), side="right")
            first_dose[in_class] = np.tile(steps, draws)

        schedule = np.argsort(first_dose, axis=1, kind="stable")
        relaxed_anchors = np.take_along_axis(anchors, schedule, axis=1)
        selected = _candidate_sequences(difference, relaxed_anchors, candidates)
        choices = _free_choices(relaxed_anchors, candidates)
        pairs = _pack_pairs(sides, side, difference, relaxed_anchors, selected, choices)
        _record(*result["same_volume"], *pairs, relaxed_prefixes)


def assignments(rows, h, actual, risk, labels, draws, seed, extra=None):
    """Return {rule: (U routes, diagnostics)} for KSDD2 in input row order.

    H and U are boolean masks, risk has finite FP64 values in H, and labels
    are integers 0 (normal), 1 (micro), or 2 (other anomaly). H groups each
    contain one image. Optional integer extra bins denote the G rank strata.

    Routes have axes (strategy, dose, draw, image). Diagnostics omit the image
    axis. Changed counts both images in a pair. Distance (absolute risk
    difference), choices (eligible unused candidates before selection), and
    same (same candidate as the rule's random strategy for that anchor) are
    pair means over the dose prefix, with zero for empty prefixes.

    Free and target share the untouched P28d stream. Strict and same_volume
    share direction-specific streams keyed by (*seed.spawn_key, STRICT_STREAM,
    side), with side 0 for L and 1 for U, and preserve entropy and pool_size.
    Each stream advances over sorted (product, G bin) strata that use it.
    """
    if h.shape != (len(rows),) or h.dtype != np.bool_:
        raise ValueError("H must be a boolean mask in cohort order")
    if actual.shape != h.shape or actual.dtype != np.bool_ or np.any(actual & ~h):
        raise ValueError("U must be a boolean subset of H in cohort order")
    if risk.shape != h.shape or risk.dtype != np.float64 or not np.isfinite(risk[h]).all():
        raise ValueError("H risk must be finite FP64 in cohort order")
    if (labels.shape != h.shape or not np.issubdtype(labels.dtype, np.integer)
            or np.any((labels < 0) | (labels > 2))):
        raise ValueError("Labels must be integers 0, 1, or 2 in cohort order")
    if extra is not None and (extra.shape != h.shape or not np.issubdtype(extra.dtype, np.integer)):
        raise ValueError("Extra strata must be integer bins in cohort order")
    if not isinstance(draws, (int, np.integer)) or draws < 1:
        raise ValueError("Draw count must be a positive integer")
    if not isinstance(seed, np.random.SeedSequence):
        raise ValueError("Seed must be a NumPy SeedSequence")

    groups = {}
    for index in np.flatnonzero(h):
        row = rows[index]
        key = (row["category"], row["group_id"])
        if key in groups:
            raise ValueError(f"Expected one H image per KSDD2 group: {key}")
        groups[key] = index
    strata = defaultdict(lambda: ([], []))
    for (product, _), index in sorted(groups.items()):
        rank = None if extra is None else int(extra[index])
        strata[product, rank][int(actual[index])].append(index)

    shape = (len(STRATEGIES), len(DOSES), draws)
    result = {
        rule: (
            np.broadcast_to(actual, (*shape, h.size)).copy(),
            {
                "changed": np.zeros(shape, dtype=np.int64),
                "distance": np.zeros(shape),
                "choices": np.zeros(shape),
                "same": np.zeros(shape),
            },
        )
        for rule in RULES
    }
    rng = np.random.default_rng(seed)
    strict_rngs = tuple(
        np.random.default_rng(np.random.SeedSequence(
            seed.entropy, spawn_key=(*seed.spawn_key, STRICT_STREAM, side), pool_size=seed.pool_size
        ))
        for side in (0, 1)
    )
    for (product, _), groups_by_side in sorted(strata.items()):
        if not all(groups_by_side):
            continue
        sides = tuple(np.asarray(indices, dtype=np.intp) for indices in groups_by_side)
        side = int(len(sides[1]) < len(sides[0]))
        opposite = 1 - side
        difference = np.abs(risk[sides[0]][:, None] - risk[sides[1]])
        if not np.isfinite(difference).all():
            raise ValueError(f"Group risk distance is non-finite in product {product}")

        distance = difference if side == 0 else difference.T
        count = len(sides[side])
        prefixes = _prefixes(count)
        anchors = _permutations(rng, np.arange(count), draws)
        candidates = _permutations(rng, np.arange(len(sides[opposite])), draws)
        selected = _candidate_sequences(distance, anchors, candidates)
        choices = _free_choices(anchors, candidates)
        pairs = _pack_pairs(sides, side, distance, anchors, selected, choices)
        _record(*result["free"], *pairs, prefixes)
        selected, choices = _targeted_sequences(distance, anchors, candidates, labels[sides[opposite]])
        pairs = _pack_pairs(sides, side, distance, anchors, selected, choices)
        _record(*result["target"], *pairs, prefixes)

        side_labels = tuple(labels[indices].astype(np.intp, copy=False) for indices in sides)
        _strict_exchange(result, sides, side_labels, difference, draws, strict_rngs)

    for _, diag in result.values():
        pair_count = diag["changed"] // 2
        for name in ("distance", "choices", "same"):
            np.divide(diag[name], pair_count, out=diag[name], where=pair_count != 0)
    return result
