"""Factor effects for the 90-cell E006 cross with paired calibration bootstrap."""

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
from itertools import combinations, product

import numpy as np

import statistics6
from stats_bootstrap6 import REPS, SEED, aggregate, intervals, product_estimates


METRICS = ("micro_tp", "fp", "tp", "auroc", "ap")
CONFIDENCE = .95
RANK_DIRECTION_TOLERANCE = 1e-12
BASE_AXES = ("D", "A", "lambda")
ACTIVE_AXES = (*BASE_AXES, "beta", "C")
LEVELS = {
    "D": ("base", "res"),
    "A": ("base", "mid", "ap"),
    "lambda": (2, 4, 8),
    "beta": ("fixed", "linear"),
    "C": ("base", "rank"),
}
OFF = ("off", "base")
ACTIVE_STATES = tuple(product(LEVELS["beta"], LEVELS["C"]))
FACTOR_CELLS = tuple(
    (*base, *state)
    for base in product(*(LEVELS[axis] for axis in BASE_AXES))
    for state in (OFF, *ACTIVE_STATES)
)


@dataclass(frozen=True)
class Change:
    axis: str
    low: str | int | tuple[str, str]
    high: str | int | tuple[str, str]


@dataclass(frozen=True)
class Contrast:
    section: str
    changes: tuple[Change, ...]
    backgrounds: tuple[dict, ...]
    corners: np.ndarray

    @property
    def description(self):
        fields = dict(section=self.section, order=len(self.changes))
        identifiers = [self.section]
        for n, change in enumerate(self.changes, 1):
            low, high = change.low, change.high
            if change.axis == "suppression":
                low, high = "off", "/".join(high)
            fields.update({f"factor_{n}": change.axis, f"from_{n}": low, f"to_{n}": high})
            identifiers.append(f"{change.axis}={low}>{high}")
        if len(self.changes) == 1:
            fields.update(factor_2=None, from_2=None, to_2=None)
        return dict(effect_id=":".join(identifiers), **fields)

    def evaluate(self, values):
        """Evaluate point and draw rows under the same signed corner weights."""
        cells = values[:, self.corners]
        first_at_low = cells[:, :, 1] - cells[:, :, 0]
        if len(self.changes) == 1:
            return first_at_low
        first_at_high = cells[:, :, 3] - cells[:, :, 2]
        return first_at_high - first_at_low


def _cell_key(section, values):
    if section == "active":
        state = values["beta"], values["C"]
    elif section == "off":
        state = OFF
    else:
        state = values["suppression"]
    return (*(values[axis] for axis in BASE_AXES), *state)


def _contrast(section, axes, changes, columns):
    varying = tuple(change.axis for change in changes)
    background_axes = tuple(axis for axis in axes if axis not in varying)
    # First axis changes fastest, so a two-axis row is m00, m10, m01, m11.
    levels = [(change.low, change.high) for change in reversed(changes)]
    assignments = [
        dict(zip(varying, reversed(values), strict=True)) for values in product(*levels)
    ]
    backgrounds, corners = [], []
    for values in product(*(LEVELS[axis] for axis in background_axes)):
        context = dict(zip(background_axes, values, strict=True))
        backgrounds.append({axis: context.get(axis) for axis in ACTIVE_AXES})
        if section == "off":
            backgrounds[-1]["beta"] = "off"
        corners.append([columns[_cell_key(section, context | changed)] for changed in assignments])
    return Contrast(section, changes, tuple(backgrounds), np.asarray(corners, dtype=np.intp))


def _axis_changes(axis):
    levels = LEVELS[axis]
    pairs = [(levels[0], levels[1])]
    if len(levels) == 3:
        pairs.extend(((levels[1], levels[2]), (levels[0], levels[2])))
    return tuple(Change(axis, low, high) for low, high in pairs)


def _inventory(columns):
    changes = {axis: _axis_changes(axis) for axis in ACTIVE_AXES}
    for section, axes in (("active", ACTIVE_AXES), ("off", BASE_AXES)):
        for order in (1, 2):
            for contrast_axes in combinations(axes, order):
                for selected in product(*(changes[axis] for axis in contrast_axes)):
                    yield _contrast(section, axes, selected, columns)
    axes = ("suppression", *BASE_AXES)
    for state in ACTIVE_STATES:
        switch = Change("suppression", OFF, state)
        yield _contrast("activation", axes, (switch,), columns)
        for axis in BASE_AXES:
            for change in changes[axis]:
                yield _contrast("activation", axes, (switch, change), columns)


def _family_radius(averaged_interactions):
    """Return the unstudentized max-centered-deviation radius and complete draw count."""
    point = averaged_interactions[0]
    draws = averaged_interactions[1:]
    complete = np.isfinite(draws).all(axis=1)
    usable = int(complete.sum())
    if not usable or not np.isfinite(point).all():
        return None, 0
    maxima = np.max(np.abs(draws[complete] - point), axis=1)
    return float(np.quantile(maxima, CONFIDENCE, method="linear")), usable


def _point_summary(points, metric):
    defined = points[np.isfinite(points)]
    tolerance = RANK_DIRECTION_TOLERANCE if metric in ("auroc", "ap") else 0
    negative = int(np.count_nonzero(defined < -tolerance))
    positive = int(np.count_nonzero(defined > tolerance))
    return dict(
        background_min=float(defined.min()) if defined.size else None,
        background_max=float(defined.max()) if defined.size else None,
        background_negative=negative, background_zero=int(defined.size) - negative - positive,
        background_positive=positive, background_undefined=len(points) - int(defined.size),
        direction_flip=bool(negative and positive),
    )


def _metrics_tables(ds, estimates, inventory):
    interactions = [i for i, spec in enumerate(inventory) if len(spec.changes) == 2]
    summaries = [dict(dataset=ds, **spec.description) for spec in inventory]
    background_rows = [
        [dict(dataset=ds, effect_id=row["effect_id"], **background)
         for background in spec.backgrounds]
        for row, spec in zip(summaries, inventory, strict=True)
    ]
    average_rows = [[] for _ in inventory]
    for metric in METRICS:
        values = estimates[metric]
        averaged = np.empty((len(values), len(inventory)), dtype=np.float64)
        observed_contexts = []
        for i, (spec, rows) in enumerate(zip(inventory, background_rows, strict=True)):
            contexts = spec.evaluate(values)
            averaged[:, i] = contexts.mean(axis=1)
            observed_contexts.append(contexts[0].copy())
            low, high, valid = intervals(contexts)
            for row, point, lo, hi, n in zip(rows, contexts[0], low, high, valid, strict=True):
                row.update({
                    f"{metric}_point": statistics6._finite(point),
                    f"{metric}_low": statistics6._finite(lo),
                    f"{metric}_high": statistics6._finite(hi),
                    f"{metric}_valid": int(n),
                })
        low, high, valid = intervals(averaged)
        radius, family_valid = _family_radius(averaged[:, interactions])
        for i, row in enumerate(summaries):
            point = statistics6._finite(averaged[0, i])
            joint = row["order"] == 2
            have_bounds = joint and radius is not None
            average_rows[i].append(dict(
                row, metric=metric, point=point,
                low=statistics6._finite(low[i]), high=statistics6._finite(high[i]), valid=int(valid[i]),
                backgrounds=len(observed_contexts[i]), **_point_summary(observed_contexts[i], metric),
                joint_low=point - radius if have_bounds else None,
                joint_high=point + radius if have_bounds else None,
                joint_radius=radius if joint else None,
                family_size=len(interactions) if joint else None,
                family_valid=family_valid if joint else None,
            ))
    return ([row for group in average_rows for row in group],
            [row for group in background_rows for row in group])


def _bootstrap(cal, test, used, cuts):
    cal_rng, test_rng = map(np.random.default_rng, np.random.SeedSequence(SEED).spawn(2))
    selected = [cal.arm_ids.index(arm) for arm in used]
    products = []
    for category, test_rows in test.products.items():
        cal_rows = cal.products[category]
        products.append(product_estimates(
            cal.scores[np.ix_(cal_rows, selected)], test.scores[np.ix_(test_rows, selected)],
            test.labels[test_rows], [cal.samples[i]["group_id"] for i in cal_rows],
            [test.samples[i]["group_id"] for i in test_rows],
            np.asarray([cuts[category][arm] for arm in used]), REPS, cal_rng, test_rng,
        ))
    return aggregate(products)


def summarize(ds, cal_samples, cal_scores, test_samples, test_scores, arms, cuts, cells):
    """Return equal-background-weight contrasts and their paired uncertainty.

    `cells` maps every (D, A, lambda, beta, C) in FACTOR_CELLS to its score
    column. The C placeholder in the off rows of that mapping denotes the
    one off cell per D/A/lambda combination. Public off backgrounds leave C
    blank. Each 2x2 estimate is (m11 - m01) - (m10 - m00) with the first axis
    changing first. Mean effects assign each remaining factor combination
    equal weight. Each activation pairs its layer of the cross to the same
    off cell at that D/A/lambda, then applies the named moderator contrast.

    Counts pool all products and AUROC/AP average defined product metrics,
    following E006. Observed row 0 and 2,000 independently recalibrated,
    paired draws use the original E006 bootstrap. For each metric in one
    dataset, the 73 average two-axis contrasts
    share a 95% band using the linear 95th percentile of the draw-wise maximum
    absolute centered deviation over these 73 columns, without clipping.
    The pointwise bounds are the 2.5th and 97.5th percentiles per contrast.
    """
    arms = tuple(arms)
    if not isinstance(cells, Mapping) or cells.keys() != set(FACTOR_CELLS):
        raise ValueError("cells must contain exactly the 90 declared E006 factor combinations")
    used = tuple(cells[key] for key in FACTOR_CELLS)
    if len(set(used)) != len(used) or set(used) - set(arms):
        raise ValueError("the 90 cells require distinct supplied score columns")
    cal = statistics6._prepare(ds, "cal", cal_samples, cal_scores, arms, None)
    calibration = statistics6._calibration(ds, cal)
    if calibration.cuts != cuts:
        raise ValueError("frozen cutoffs disagree with calibration input")
    test = statistics6._prepare(ds, "test", test_samples, test_scores, arms, None)
    if cal.ids & test.ids or cal.groups & test.groups:
        raise ValueError("calibration and test share an ID or group")
    if cal.products.keys() != test.products.keys():
        raise ValueError("calibration and test product sets differ")

    inventory = tuple(_inventory({key: i for i, key in enumerate(FACTOR_CELLS)}))
    estimates = _bootstrap(cal, test, used, calibration.cuts)
    average_rows, background_rows = _metrics_tables(ds, estimates, inventory)
    return dict(
        factor_analysis=[dict(
            dataset=ds, calibration_sha256=calibration.digest,
            cal_input_sha256=calibration.input_sha256, test_input_sha256=test.sha256,
            cell_map_sha256=hashlib.sha256(
                statistics6._canonical_bytes(tuple(zip(FACTOR_CELLS, used, strict=True)))
            ).hexdigest(),
            repetitions=REPS, seed=SEED, confidence=CONFIDENCE,
            cells=len(used), products=len(test.products), n_cal=len(cal.samples), n_test=len(test.samples),
            effects=len(inventory), backgrounds=len(background_rows),
            family_size=sum(len(spec.changes) == 2 for spec in inventory),
            rank_direction_tolerance=RANK_DIRECTION_TOLERANCE,
        )],
        factor_effects=average_rows,
        factor_background=background_rows,
    )
