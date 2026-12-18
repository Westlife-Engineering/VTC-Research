"""P14f score interventions, tie-aware decomposition and paired permutations."""
from itertools import product

import numpy as np

ARMS = ('V', 'S', 'V_plus_delta', 'S_plus_delta')
PRECISIONS = ('fp64', 'round6_half_even')
SCHEMES = ('all', 'within_label')
SHIFTS = ('zero', 'delta')
PAIRS = ('inside_inside', 'outside_outside', 'inside_outside', 'outside_inside', 'total')
METRICS = ('auroc', 'auroc_inside', 'auroc_outside',
           *('auc_contrib_' + key for key in PAIRS[:-1]),
           'ap', 'ap_contrib_inside', 'ap_contrib_outside', 'ap_inside')
EFFECTS = {
    'response_zero': (-1, 1, 0, 0),
    'response_delta': (0, 0, -1, 1),
    'shift_V': (-1, 0, 1, 0),
    'shift_S': (0, -1, 0, 1),
    'restore_total': (-1, 0, 0, 1),
    'response_shift_interaction': (1, -1, -1, 1),
}
SEED = 42
REPS = 4095
BATCH = 256
TAIL_EPS = 1e-12


def require(ok, message):
    if not ok:
        raise ValueError(message)


def populations(labels, inside):
    require(labels.ndim == 1 and labels.shape == inside.shape and
            labels.dtype == inside.dtype == np.bool_, 'binary labels and group mask required')
    pos_in, pos_out = np.count_nonzero(labels & inside), np.count_nonzero(labels & ~inside)
    neg_in, neg_out = np.count_nonzero(~labels & inside), np.count_nonzero(~labels & ~inside)
    require(min(pos_in, pos_out, neg_in, neg_out) > 0, 'two classes required on each side')
    return pos_in, pos_out, neg_in, neg_out


def denominators(pop):
    pos_in, pos_out, neg_in, neg_out = pop
    return np.array([pos_in * neg_in, pos_out * neg_out, pos_in * neg_out,
                     pos_out * neg_in, (pos_in + pos_out) * (neg_in + neg_out)])


def rank_metrics(values, labels, inside):
    """Return metric columns and exact twice-wins for each positive/negative pair cell."""
    pop = populations(labels, inside)
    require(values.ndim == 2 and values.shape[1] == len(labels) and len(values) > 0 and
            values.dtype == np.float64 and np.isfinite(values).all(), 'finite FP64 score panel required')
    rows, size = values.shape
    indices = np.argsort(-values, axis=1, kind='stable')
    ordered = np.take_along_axis(values, indices, axis=1)
    starts = np.column_stack((np.ones(rows, dtype=bool), ordered[:, 1:] != ordered[:, :-1]))
    blocks = (np.cumsum(starts, axis=1) - 1) + np.arange(rows)[:, None] * size

    def count(mask):
        return np.bincount(blocks[mask[indices]], minlength=rows * size).reshape(rows, size)

    pi, po, ni, no = [count(mask) for mask in (labels & inside, labels & ~inside,
                                               ~labels & inside, ~labels & ~inside)]
    ci, co, bi, bo = [m.cumsum(axis=1) for m in (pi, po, ni, no)]
    beat_i = 2 * (pop[2] - bi) + ni
    beat_o = 2 * (pop[3] - bo) + no
    wins = np.column_stack([(p * beats).sum(axis=1)
                            for p, beats in ((pi, beat_i), (po, beat_o), (pi, beat_o), (po, beat_i))])
    wins = np.column_stack((wins, wins.sum(axis=1)))
    pairs = denominators(pop)
    contribution = wins / (2 * pairs[-1])
    rate = wins / (2 * pairs)
    hits = ci + co
    precision = hits / np.maximum(hits + bi + bo, 1)
    ap_in = (pi * precision).sum(axis=1) / (pop[0] + pop[1])
    ap_out = (po * precision).sum(axis=1) / (pop[0] + pop[1])
    ap_group = (pi * ci / np.maximum(ci + bi, 1)).sum(axis=1) / pop[0]
    metrics = np.column_stack((rate[:, 4], rate[:, 0], rate[:, 1], contribution[:, :4],
                               ap_in + ap_out, ap_in, ap_out, ap_group))
    return metrics, wins


def rounded(values):
    """Round the exact binary64 input to decimal six places, nearest with ties to even."""
    unique, inverse = np.unique(values.ravel(), return_inverse=True)
    result = np.fromiter((round(float(x), 6) for x in unique), dtype=np.float64, count=len(unique))
    return result[inverse].reshape(values.shape)


def observed(v, s, delta):
    require(v.ndim == 1 and s.shape == v.shape and v.dtype == s.dtype == np.float64 and
            np.isfinite(v).all() and np.isfinite(s).all() and np.isfinite(delta), 'FP64 endpoint scores')
    return np.stack((v, s, v + delta, s + delta))


def permutations(size, repeats=REPS):
    require(1 < size <= 255 and repeats > 0, 'permutation dimensions')
    positions = np.arange(size, dtype=np.uint8)
    rng = np.random.Generator(np.random.PCG64(SEED))
    return rng.permuted(np.broadcast_to(positions, (repeats, size)), axis=1)


def restrict_orders(orders, keep, labels):
    """Filter shared source orders, then assign in retained target order within each scheme."""
    require(orders.ndim == 2 and keep.shape == labels.shape == (orders.shape[1],) and
            keep.dtype == labels.dtype == np.bool_ and keep.any(), 'invalid permutation filter')
    all_orders = orders[keep[orders]].reshape(len(orders), int(keep.sum()))
    by_label = np.empty_like(all_orders)
    for label in (False, True):
        target = labels[keep] == label
        by_label[:, target] = all_orders[labels[all_orders] == label].reshape(len(orders), int(target.sum()))
    expected = np.broadcast_to(np.flatnonzero(keep), all_orders.shape)
    require(np.array_equal(np.sort(all_orders, axis=1), expected) and
            np.array_equal(np.sort(by_label, axis=1), expected) and
            np.all(labels[by_label] == labels[keep]), 'permutation crossed population')
    return np.stack((all_orders, by_label))


def permuted(v, s, delta, keep, orders):
    """Axes are scheme, offset, draw, retained group image. Only differences are permuted."""
    difference = (s - v)[orders]
    substituted = v[keep] + difference
    return np.stack((substituted, substituted + delta), axis=1)


def with_group(native, inside, group_scores):
    require(group_scores.ndim == 2 and native.shape == inside.shape and
            int(inside.sum()) == group_scores.shape[1], 'score/mask dimensions')
    full = np.broadcast_to(native, (len(group_scores), len(native))).copy()
    full[:, inside] = group_scores
    return full


def evaluate(native, labels, inside, chosen, shuffled):
    """Score both precision conventions without rounding any intermediate arithmetic."""
    pts = np.empty((len(PRECISIONS), len(ARMS), len(METRICS)))
    win2 = np.empty((len(PRECISIONS), len(ARMS), len(PAIRS)), dtype=np.int64)
    distributions = np.empty((len(PRECISIONS), *shuffled.shape[:-1], len(METRICS)))
    perm_win2 = np.empty((len(PRECISIONS), *shuffled.shape[:-1], len(PAIRS)), dtype=np.int64)
    for precision in range(len(PRECISIONS)):
        baseline, panel, draws = native, chosen, shuffled
        if precision:
            baseline, panel, draws = map(rounded, (baseline, panel, draws))
        pts[precision], win2[precision] = rank_metrics(with_group(baseline, inside, panel), labels, inside)
        for scheme, shift in product(range(len(SCHEMES)), range(len(SHIFTS))):
            for start in range(0, draws.shape[2], BATCH):
                end = min(start + BATCH, draws.shape[2])
                key = precision, scheme, shift, slice(start, end)
                scores = with_group(baseline, inside, draws[scheme, shift, start:end])
                distributions[key], perm_win2[key] = rank_metrics(scores, labels, inside)
    return pts, win2, distributions, perm_win2


def contrasts(arms):
    return {key: np.tensordot(weights, arms, axes=(0, 0)) for key, weights in EFFECTS.items()}


def permutation_contrasts(arms, draws):
    """Keep the V controls fixed and replace both S arms by the same assigned increments."""
    control_v = np.broadcast_to(arms[0], draws[0].shape)
    control_shift = np.broadcast_to(arms[2], draws[1].shape)
    return {key: value for key, value in contrasts(
        np.stack((control_v, draws[0], control_shift, draws[1]))).items() if key != 'shift_V'}


def compare(observed_delta, draws):
    require(draws.ndim == 1 and len(draws) > 0 and np.isfinite(draws).all() and
            np.isfinite(observed_delta), 'invalid permutation summary')
    difference = draws - observed_delta
    below = int((difference < -TAIL_EPS).sum())
    above = int((difference > TAIL_EPS).sum())
    equal = len(draws) - below - above
    lo, median, hi = np.quantile(draws, [.025, .5, .975], method='linear')
    return dict(draws=len(draws), mean=float(draws.mean()), q025=float(lo), median=float(median),
                q975=float(hi), below=below, equal=equal, above=above,
                lower_tail=below + equal, upper_tail=above + equal,
                midrank=(below + equal / 2) / len(draws))


def independent_metrics(values, labels, inside):
    """Small independent sklearn witness used for observed scores and selected draws."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    return np.array([roc_auc_score(labels, values),
                     roc_auc_score(labels[inside], values[inside]),
                     roc_auc_score(labels[~inside], values[~inside]),
                     average_precision_score(labels, values),
                     average_precision_score(labels[inside], values[inside])])
