"""P21c tie-group accounting and omission metrics from fixed answer scores."""
import numpy as np

ORIGINS = ('L', 'W', 'AP192')
MODES = ('original', 'rounded')
METRICS = ('ap', 'auroc')
OUTCOMES = ('lose', 'tie', 'win')
HEADS = ('raw', 'high_first', 'high_last', 'expected_first', 'expected_last')
GROUPS = ('score', 'low_neg', 'low_pos', 'high_neg', 'high_pos',
          'raw', 'high_first', 'high_last', 'expected_first', 'expected_last')
AP_TOL = 1.e-14


def require(ok, why):
    if not ok:
        raise ValueError(why)


def rounded(scores):
    """Return the nearest 1/8-grid score in the original score units."""
    return np.rint(np.asarray(scores) * 8) / 8


def strata(y, score):
    """Sort scores descending and identify the start and size of each exact tie."""
    require(y.ndim == score.ndim == 1 and y.shape == score.shape and len(y) > 0
            and np.isin(y, (0, 1)).all() and np.isfinite(score).all(), 'invalid labels or scores')
    order = np.argsort(-score, kind='stable')
    values = score[order]
    start = np.r_[0, 1 + np.flatnonzero(values[1:] != values[:-1])]
    sizes = np.diff(start, append=len(y))
    return order, values[start], start, sizes


def divide_top(value, count):
    return np.divide(value, count, out=np.zeros_like(value, dtype=float), where=count > 0)


def expected_split(n, p, size, prev_n, prev_p, total_p):
    """Expected AP change if the first child is a uniform size-'size' subset."""
    mean = size * p / n
    # Var(X) is zero when a group contains just one item.
    var = divide_top(mean * (n - p) * (n - size), n * (n - 1))
    former = divide_top(prev_p * mean + mean * mean + var, prev_n + size)
    latter = mean * (prev_p + p) / (prev_n + n)
    return (former - latter) / total_p


def tie_groups(y, high, score):
    """Masses and conditional random gains for two orders of every score tie."""
    order, values, start, n = strata(y, score)
    require(high.shape == y.shape and np.isin(high, (0, 1)).all(), 'invalid gate')
    label = y[order]
    flag = high[order]
    p = np.add.reduceat(label, start)
    high_n = np.add.reduceat(flag.astype(np.int64), start)
    high_p = np.add.reduceat(label * flag, start)
    low_p = p - high_p
    low_n = n - high_n
    end_n = n.cumsum()
    end_p = p.cumsum()
    all_p = end_p[-1]
    require(0 < all_p < len(y), 'AP requires both classes')
    prev_n = end_n - n
    prev_p = end_p - p
    tied = end_p / end_n
    raw = p * tied / all_p

    def order_mass(size, positives):
        first = divide_top(prev_p + positives, prev_n + size)
        actual = (positives * first + (p - positives) * tied) / all_p
        expected = expected_split(n, p, size, prev_n, prev_p, all_p)
        unsplit = (size == 0) | (size == n)
        require(np.allclose(actual[unsplit], raw[unsplit], rtol=0, atol=AP_TOL)
                and np.allclose(expected[unsplit], 0, rtol=0, atol=AP_TOL), 'one-side split')
        return actual, np.where(unsplit, 0., expected)

    high_first, expected_first = order_mass(high_n, high_p)
    high_last, expected_last = order_mass(low_n, low_p)
    columns = np.column_stack((raw, high_first, high_last, expected_first, expected_last))
    groups = np.column_stack((values, low_n-low_p, low_p, high_n-high_p, high_p, columns))
    return columns.sum(0), groups


def average_precision(y, score):
    order, _, start, n = strata(y, score)
    p = np.add.reduceat(y[order], start)
    return (p * p.cumsum() / n.cumsum()).sum() / p.sum()


def ap_groups(y, score):
    """AP and all leave-one-out APs in image order on one fixed endpoint."""
    order, _, start, n = strata(y, score)
    p = np.add.reduceat(y[order], start)
    end_n = n.cumsum()
    end_p = p.cumsum()
    total_p = end_p[-1]
    require(1 < total_p < len(y) - 1, 'image omission must preserve both classes')

    mass = p * end_p / end_n
    prefix = np.r_[0., mass.cumsum()[:-1]]
    group = np.repeat(np.arange(len(n)), n)
    removed = np.empty(len(y))
    for label in (0, 1):
        precision = divide_top(end_p - label, end_n - 1)
        updated_mass = p * precision
        suffix = np.r_[updated_mass[:0:-1].cumsum()[::-1], 0.]
        changes = (prefix + (p - label) * precision + suffix) / (total_p - label)
        idx = order[y[order] == label]
        removed[idx] = changes[group[y[order] == label]]
    return mass.sum() / total_p, removed


def endpoint(y, score):
    """AP, AUROC, all image omissions, and twice-signed pair ranks on a fixed high side."""
    ap, ap_without = ap_groups(y, score)
    pos = y == 1
    pairs = np.sign(score[pos, None] - score[None, ~pos]).astype(np.int8)
    weights = pairs + 1
    twice = weights.sum()
    n_pos, n_neg = pairs.shape
    auc = twice / (2 * n_pos * n_neg)
    auc_without = np.empty(len(y))
    auc_without[pos] = (twice - weights.sum(1)) / (2 * (n_pos - 1) * n_neg)
    auc_without[~pos] = (twice - weights.sum(0)) / (2 * n_pos * (n_neg - 1))
    return np.array([ap, auc]), np.column_stack((ap_without, auc_without)), pairs


def transition(left, right):
    """Each positive-negative pair votes once in the L-outcome by W-outcome table."""
    require(left.shape == right.shape, 'comparison population')
    table = np.bincount((3 * (left + 1) + right + 1).ravel(), minlength=9).reshape(3, 3)
    require(table.sum() == left.size, 'positive-negative pair accounting')
    return table


def margin_auc(table):
    """Recover both endpoint AUROCs from the transition marginals."""
    weight = np.array([0, 1, 2])
    return np.array([weight @ table.sum(axis=1), weight @ table.sum(axis=0)]) / (2 * table.sum())
