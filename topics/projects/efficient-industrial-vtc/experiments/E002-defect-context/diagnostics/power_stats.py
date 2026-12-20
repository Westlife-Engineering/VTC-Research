"""Stratified empirical planning simulations for the development panel."""

from collections import defaultdict
from math import ceil, expm1, log, log1p

import numpy as np

from .analysis import BOOTSTRAPS


SEED = 421024
OUTER_DRAWS = 256
PER_CLASS = (4, 8, 16, 32, 64, 128)
TOLERANCE = .02
POWER_TARGET = .80
DIRECTION_EFFECTS = (0., .02, .05, .10)
ALARM_INCREASES = (0., .02, .04)
MIN_CLASS_SUPPORT = 2
ZERO_EVENT_N = ceil(log(.025) / log1p(-TOLERANCE))
EPS = 1e-10


def divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full(np.shape(numerator), np.nan),
                     where=denominator > 0)


def zero_event_upper(n):
    """Upper rate at the 97.5% one-sided confidence level, given zero events."""
    return -expm1(log(.025) / n) if n else None


def probability(flags):
    """Monte Carlo uncertainty on the estimated probability, with all trials included."""
    n = len(flags)
    k = int(np.count_nonzero(flags))
    p = k / n
    z = 1.959963984540054
    scale = 1 + z**2 / n
    mid = (p + z**2 / (2 * n)) / scale
    radius = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / scale
    return dict(probability=p, mc_ci95=[max(0., mid - radius), min(1., mid + radius)])


def finite_quantiles(values, probabilities=(.05, .5, .95)):
    values = values[np.isfinite(values)]
    return np.quantile(values, probabilities).tolist() if len(values) else None


def _scenarios(classes):
    grouped = defaultdict(list)
    for index, name in enumerate(classes):
        grouped[name].append(index)
    by_class = {name: np.asarray(indices) for name, indices in sorted(grouped.items())}
    observed = {name: len(indices) for name, indices in by_class.items()}
    yield "observed-allocation", by_class, observed
    for size in PER_CLASS:
        if set(observed.values()) != {size}:
            yield f"{size}-per-class", by_class, dict.fromkeys(by_class, size)


def _pilot_support(totals, denominators, by_class):
    # Only variation among co-eligible objects can identify the paired outcome variability in a class.
    means = divide(totals, denominators)
    eligible = denominators > 0
    support = np.array([eligible[indices].sum(axis=0) for indices in by_class.values()])
    heterogeneity = np.zeros(totals.shape[1], dtype=bool)
    for indices in by_class.values():
        for column in np.flatnonzero(eligible[indices].sum(axis=0) >= 2):
            values = means[indices, column]
            heterogeneity[column] |= np.ptp(values[np.isfinite(values)]) > EPS
    return support, heterogeneity


def _draw_matrices(rng, by_class, allocation, objects, n_trials, inner):
    """One count per physical object, applied unchanged to every column and view."""
    outer_counts = np.zeros((n_trials, objects))
    inner_counts = np.zeros((inner, n_trials, objects))
    for category, indices in by_class.items():
        n = allocation[category]
        counts = rng.multinomial(n, np.full(len(indices), 1 / len(indices)), size=n_trials)
        outer_counts[:, indices] = counts
        inner_counts[:, :, indices] = rng.multinomial(n, counts / n, size=(inner, n_trials))
    return outer_counts, inner_counts


def _intervals(rng, by_class, allocation, totals, denominators, active, outer, inner):
    objects, columns = totals.shape
    bounds = np.full((2, outer, columns), np.nan)
    min_class = np.full((outer, columns), max(allocation.values()), dtype=float)
    eligible_drawn = np.zeros((outer, columns))
    numerators = totals[:, active]
    divisors = denominators[:, active]
    eligible = (denominators > 0).astype(float)

    # The dense matrix product shares the same bootstrap draws across correlated outcomes.
    for start in range(0, outer, 12):
        stop = min(outer, start + 12)
        trials = stop - start
        draws, nested = _draw_matrices(rng, by_class, allocation, objects, trials, inner if active.any() else 0)
        eligible_drawn[start:stop] = draws @ eligible
        for indices in by_class.values():
            sampled = draws[:, indices] @ eligible[indices]
            np.minimum(min_class[start:stop], sampled, out=min_class[start:stop])
        if active.any():
            flat = nested.reshape(inner * trials, objects)
            ratios = divide(flat @ numerators, flat @ divisors).reshape(inner, trials, -1)
            bounds[:, start:stop, active] = np.quantile(ratios, [.025, .975], axis=0)
    return bounds, eligible_drawn, min_class


def _direction(lo, hi, sign, delta=0.):
    lower, upper = (lo, hi) if sign == 1 else (-hi, -lo)
    return lower + delta > EPS, upper + delta < -EPS


def _alarm_gate(lo, hi, shift=0.):
    return hi + shift <= TOLERANCE + EPS, lo + shift > TOLERANCE + EPS


def _decisions(positive, negative):
    return dict(support=probability(positive), oppose=probability(negative),
                inconclusive=probability(~(positive | negative)))


def _evaluate(lo, hi, eligible, min_class, center, sign, alarm):
    valid = np.isfinite(lo) & (hi - lo > EPS)
    lo, hi = np.where(valid, lo, np.nan), np.where(valid, hi, np.nan)
    covers = (lo <= center + EPS) & (hi >= center - EPS)
    result = dict(empirical_center=float(center) if np.isfinite(center) else None,
                  eligible_objects_q05_q50_q95=finite_quantiles(eligible),
                  minimum_objects_across_classes_q05_q50_q95=finite_quantiles(min_class),
                  all_classes_at_least_two=probability(min_class >= MIN_CLASS_SUPPORT),
                  interval_available=probability(valid), coverage_all_trials=probability(covers),
                  coverage_given_interval=probability(covers[valid]) if valid.any() else None,
                  width_q05_q50_q95=finite_quantiles(hi - lo),
                  width_at_most_four_pp=probability(hi - lo <= 2 * TOLERANCE + EPS))
    if sign:
        result["empirical_direction"] = _decisions(*_direction(lo, hi, sign))
        result["centered_direction_sensitivity"] = [
            dict(effect=sign * delta, **_decisions(*_direction(lo - center, hi - center, sign, delta)))
            for delta in DIRECTION_EFFECTS]
    if alarm:
        result["empirical_alarm_bound"] = _decisions(*_alarm_gate(lo, hi))
        result["eligible_count_reaches_zero_event_benchmark"] = probability(eligible >= ZERO_EVENT_N)
        result["centered_alarm_sensitivity"] = [
            dict(delta=delta, **_decisions(*_alarm_gate(lo - center, hi - center, delta)))
            for delta in ALARM_INCREASES]
    return result, lo, hi


def simulate(classes, totals, denominators, directions, alarm_gates, question_groups, *,
             outer=OUTER_DRAWS, inner=BOOTSTRAPS):
    """Return per-metric and joint auto-question projections for the fixed allocation grid."""
    summaries, joint = [[] for _ in directions], {key: [] for key in question_groups}
    for step, (name, by_class, allocation) in enumerate(_scenarios(classes)):
        weights = np.zeros((len(classes), 1))
        for category, indices in by_class.items():
            weights[indices] = allocation[category] / len(indices)
        center = divide((weights.T @ totals)[0], (weights.T @ denominators)[0])
        support, active = _pilot_support(totals, denominators, by_class)
        rng = np.random.default_rng(np.random.SeedSequence([SEED, step]))
        bounds, eligible, min_class = _intervals(rng, by_class, allocation, totals, denominators, active, outer, inner)
        scenario = dict(allocation=name, objects=sum(allocation.values()), per_class=allocation)
        decisions_lo, decisions_hi = np.full_like(bounds, np.nan)
        for column, sign in enumerate(directions):
            report, decisions_lo[:, column], decisions_hi[:, column] = _evaluate(
                *bounds[:, :, column], eligible[:, column], min_class[:, column], center[column],
                sign, alarm_gates[column])
            report.update(scenario, pilot_classes_with_two=int((support[:, column] >= MIN_CLASS_SUPPORT).sum()),
                          pilot_outcome_variation_identified=bool(active[column]))
            summaries[column].append(report)
        for key, columns in question_groups.items():
            lo, hi = decisions_lo[:, columns], decisions_hi[:, columns]
            width = probability((hi - lo <= 2 * TOLERANCE + EPS).all(axis=1))
            report = dict(**scenario, all_auto_ci_width_at_most_four_pp=width)
            sign = directions[columns[0]]
            if sign:
                support_empirical = _direction(lo, hi, sign)[0].all(axis=1)
                power_5pp = _direction(lo - center[columns], hi - center[columns], sign, .05)[0].all(axis=1)
                report.update(empirical_all_auto_expected_directions=probability(support_empirical),
                              centered_all_auto_expected_directions_at_five_pp=probability(power_5pp))
            joint[key].append(report)
    return summaries, joint
