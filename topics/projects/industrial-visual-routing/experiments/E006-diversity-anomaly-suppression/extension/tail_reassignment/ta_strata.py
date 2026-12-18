"""P28c conditional routing within product and observed H-risk strata."""

from collections import defaultdict
from itertools import chain
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'concentration'))
from cp_frequency import choose_groups, require


def _reachable(groups, omitted_size, total):
    """Check the attainable image total after excluding one group of a given size."""
    if total == 0:
        return True
    target = 1 << total
    limit = (target << 1) - 1
    possible = 1
    for size, members in groups.items():
        # Binary chunks of equal-size groups represent any feasible multiplicity.
        remaining = min(len(members) - (size == omitted_size), total // size)
        chunk = 1
        while remaining:
            used = min(remaining, chunk)
            possible = (possible | (possible << (size * used))) & limit
            if possible & target:
                return True
            remaining -= used
            chunk *= 2
    return False


def _movable_sizes(groups, actual, selected, images):
    # Solve for the smaller side of the stratum to limit the reachable totals.
    target_is_u = selected <= images - selected
    total = min(selected, images - selected)
    if total == 0:
        return
    for size, members in groups.items():
        in_target = sum(bool(actual[group[0]]) == target_is_u for group in members)
        if 0 < in_target < len(members):
            yield size  # Any member can exchange with an opposite-route group of the same size.
        else:
            # Fix any member to the opposite route and fill the remaining quota.
            required = total if in_target else total - size
            if required >= 0 and _reachable(groups, size, required):
                yield size


def assignments(rows, h, actual, risk, level, draws, rng):
    """Return conditional draws, stratum audits and exact per-image L/U mobility.

    Call separately for each library and split in cohort order. Level zero
    uses adjacent rank pairs. Other levels use equal-rank-width bins. All
    equal group maxima take the bin of their earliest position in the sorted
    sequence. Audit risk bounds refer to those group maxima. Mobility is
    feasibility over all equal-frequency assignments, independent of the draws.
    """
    require(h.shape == actual.shape == (len(rows),)
            and h.dtype == actual.dtype == np.bool_ and not (actual & ~h).any(), 'mask eligibility')
    require(risk.shape == h.shape and risk.dtype == np.float64 and np.isfinite(risk[h]).all(),
            'H risk must be finite FP64 in cohort order')
    require(isinstance(level, (int, np.integer)) and level in (0, 1, 2, 4, 8, 16), 'risk level')
    level = int(level)

    products = defaultdict(lambda: defaultdict(list))
    for j in np.flatnonzero(h):
        row = rows[j]
        products[row['category']][row['group_id']].append(j)

    routes = np.zeros((draws + 1, len(rows)), dtype=bool)
    routes[0] = actual
    strata = []
    mobility = np.zeros(len(rows), dtype=bool)
    for product, members in sorted(products.items()):
        ranked = sorted(((name, group, float(risk[group].max())) for name, group in members.items()),
                        key=lambda entry: entry[2])
        bins = defaultdict(list)
        for pos, (name, group, z) in enumerate(ranked):
            if pos == 0 or z != ranked[pos - 1][2]:
                first = pos
            bin_id = first * level // len(ranked) if level else first // 2
            bins[bin_id].append((name, group, z))

        for bin_id, entries in bins.items():
            groups = defaultdict(list)
            eligible = []
            # Preserve P28's order within each size bucket and its random stream at level 1.
            for name, group, _ in sorted(entries):
                require(np.all(actual[group] == actual[group[0]]), 'split W choice in H group ' + name)
                groups[len(group)].append(group)
                eligible.extend(group)
            images = len(eligible)
            selected = int(actual[eligible].sum())
            for i, picks in enumerate(choose_groups(groups, selected, draws, rng), 1):
                routes[i, list(chain.from_iterable(picks))] = True
            require((routes[:, eligible].sum(1) == selected).all(), 'shuffle changed stratum frequency')

            movable_sizes = _movable_sizes(groups, actual, selected, images)
            movable = [j for size in movable_sizes for group in groups[size] for j in group]
            mobility[movable] = True
            strata.append(dict(product=product, bin=int(bin_id), H_images=images, U_images=selected,
                               H_groups=len(entries), movable_images=len(movable),
                               risk_min=entries[0][2], risk_max=entries[-1][2]))

    return routes, strata, mobility
