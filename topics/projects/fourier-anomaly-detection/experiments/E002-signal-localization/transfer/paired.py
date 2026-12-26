"""Paired transfer metrics with fixed class support and shared group bootstrap draws."""
from __future__ import annotations

import numpy as np
import pandas as pd

from signalops.statistics import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, EPSILON, STRATA


_KEYS = ['db', 'category', 'group', 'stratum']


def _draw_class(delta, strata, rng):
    """Matrix version of signalops.statistics.bootstrap_class, including missing groups."""
    total = np.zeros((BOOTSTRAP_DRAWS, delta.shape[1]), dtype=np.float64)
    valid = np.zeros(BOOTSTRAP_DRAWS, dtype=np.int64)
    for level in STRATA:
        block = delta[strata == level]
        used = np.isfinite(block[:, 0])
        if not used.any():
            continue
        # Draw the original stratum width. In a mixed stratum, groups lacking
        # a target still occupy slots, but add neither a numerator nor a count.
        n = len(block)
        block[~used] = 0.
        chunk = max(1, 200_000 // n)
        for start in range(0, BOOTSTRAP_DRAWS, chunk):
            stop = min(start + chunk, BOOTSTRAP_DRAWS)
            size = stop - start
            selected = rng.integers(n, size=(size, n))
            selected += n * np.arange(size)[:, None]
            counts = np.bincount(selected.ravel(), minlength=size*n).reshape(size, n)
            total[start:stop] += counts @ block
            valid[start:stop] += counts[:, used].sum(axis=1)
    total[valid == 0] = np.nan
    return total / np.maximum(valid, 1)[:, None]


def _group(labels, values, pairs):
    if (not labels.index.equals(values.index) or not labels.index.is_unique
            or labels.index.hasnans or not labels.columns.is_unique or not values.columns.is_unique):
        raise ValueError('expected unique matching ordered UIDs and unique columns')
    if not set(_KEYS) <= set(labels.columns) or labels[_KEYS].isna().any().any():
        raise ValueError('missing group identifiers')
    if not labels.stratum.isin(STRATA).all():
        raise ValueError('unexpected group stratum')
    if not len(values.columns) or any(not pd.api.types.is_numeric_dtype(d)
                                     or pd.api.types.is_complex_dtype(d) for d in values.dtypes):
        raise ValueError('expected numeric method columns')
    x = values.to_numpy(dtype=np.float64, na_value=np.nan)
    if np.isinf(x).any() or not np.array_equal(np.isnan(x).any(1), np.isnan(x).all(1)):
        raise ValueError('a UID must have finite values for all methods or none')
    if any(len(pair) != 2 or any(k not in values for k in pair) for pair in pairs):
        raise ValueError('unknown method or invalid pair')
    left = values.columns.get_indexer([a for a, _ in pairs])
    right = values.columns.get_indexer([b for _, b in pairs])
    # Average image-level differences just as in the original paired_metric.
    delta = x[:, left] - x[:, right]
    data = pd.DataFrame(np.column_stack((x, delta)), index=labels.index)
    keys = [labels[k].astype(object) for k in _KEYS]
    grouped = data.groupby(keys, sort=True).mean()
    if grouped.index.droplevel('stratum').has_duplicates:
        raise ValueError('expected one maximum-area stratum per group')
    return left, right, delta, grouped


def _summarize(grouped, n_methods, n_pairs):
    """Give each represented class one vote within its original database."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draw = np.zeros((BOOTSTRAP_DRAWS, n_pairs))
    db_means, classes, keys = [], [], []
    for db, database in grouped.groupby(level='db', sort=True):
        first = len(classes)
        db_draw = np.zeros_like(draw)
        for name, table in database.groupby(level='category', sort=True):
            x = table.to_numpy()
            eligible = np.isfinite(x[:, 0])
            if not eligible.any():
                continue
            keys.append(f'{db}/{name}')
            classes.append(x[eligible].mean(axis=0))
            strata = table.index.get_level_values('stratum').to_numpy()
            db_draw += _draw_class(x[:, n_methods:], strata, rng)
        if len(classes) == first:
            # An entire missing library may not silently change the estimand.
            draw[:] = np.nan
        else:
            db_means.append(np.stack(classes[first:]))
            draw += db_draw / (len(classes) - first)
    changed = np.asarray(classes, dtype=np.float64).reshape(-1, n_methods + n_pairs)[:, n_methods:]
    support = [len(rows) for rows in db_means]
    if not support or len(support) != grouped.index.get_level_values('db').nunique():
        return support, changed, None, np.full_like(draw, np.nan), [None]*n_pairs, [None]*n_pairs

    means = np.stack([rows.mean(axis=0) for rows in db_means])
    # Delete one class and recompute equal library means. Omissions that
    # remove a whole library are inadmissible, even for descriptive tables.
    leave_out, omitted = [], []
    offset = 0
    for i, rows in enumerate(db_means):
        if len(rows) > 1:
            for j in range(len(rows)):
                adjusted = means[:, n_methods:].copy()
                adjusted[i] = np.delete(rows[:, n_methods:], j, axis=0).mean(axis=0)
                leave_out.append(adjusted.mean(axis=0))
                omitted.append(keys[offset+j])
        offset += len(rows)
    if leave_out:
        without = np.stack(leave_out)
        worst = without.min(axis=0).tolist()
        which = [omitted[i] for i in without.argmin(axis=0)]
    else:
        worst, which = [None]*n_pairs, [None]*n_pairs
    return support, changed, means.mean(axis=0), draw / len(support), worst, which


def compare(labels: pd.DataFrame, values: pd.DataFrame,
            pairs: list[tuple[str, str]], m=0) -> list[dict]:
    """One row per ordered pair. All columns must share the same target UID mask.

    labels.stratum is the frozen maximum-area level for the whole group.
    An all-NaN image is out of scope for this metric, not a failed prediction.
    Callers must validate expected target membership before passing the table.
    """
    if isinstance(m, bool) or not isinstance(m, (int, np.integer)) or m < 0:
        raise ValueError('expected a nonnegative integer Bonferroni family size')
    m = int(m)
    if not pairs:
        return []
    left, right, image, grouped = _group(labels, values, pairs)
    width = len(values.columns)
    support, classes, means, draw, worst, which = _summarize(grouped, width, len(pairs))
    groups = grouped.to_numpy()[:, width:]
    valid = np.isfinite(draw).all(axis=1)
    count = int(valid.sum())
    levels = [.025, .975] + ([.025/m, 1-.025/m] if m else [])
    if count == BOOTSTRAP_DRAWS:
        intervals = np.quantile(draw, levels, axis=0)
        span = np.ptp(draw, axis=0)
    n_db = labels.db.nunique()
    paired_images = int(np.isfinite(image[:, 0]).sum())
    paired_groups = int(np.isfinite(groups[:, 0]).sum())
    rows = []
    for j, (method, control) in enumerate(pairs):
        up = int((groups[:, j] > EPSILON).sum())
        down = int((groups[:, j] < -EPSILON).sum())
        win = int((image[:, j] > EPSILON).sum())
        loss = int((image[:, j] < -EPSILON).sum())
        low = high = simultaneous_low = simultaneous_high = None
        if len(support) != n_db or min(support, default=0) < 2:
            status = 'too-few-classes'
        elif up + down < 5:
            status = 'too-few-change-groups'
        elif count != BOOTSTRAP_DRAWS:
            status = 'incomplete-bootstrap'
        elif span[j] <= EPSILON:
            status = 'degenerate-bootstrap'
        elif intervals[1, j] - intervals[0, j] <= EPSILON:
            status = 'degenerate-interval'
        else:
            status = 'eligible'
            low, high = intervals[:2, j].tolist()
            if m:
                simultaneous_low, simultaneous_high = intervals[2:, j].tolist()
        rows.append(dict(
            method=method, control=control,
            candidate_mean=None if means is None else float(means[left[j]]),
            opponent_mean=None if means is None else float(means[right[j]]),
            delta=None if means is None else float(means[width+j]),
            paired_images=paired_images, paired_groups=paired_groups,
            classes=len(classes), dbs=len(support), expected_dbs=int(n_db),
            group_increased=up, group_decreased=down, group_tied=paired_groups-up-down,
            image_increased=win, image_decreased=loss, image_tied=paired_images-win-loss,
            change_groups=up+down, better_classes=int((classes[:, j] > EPSILON).sum()),
            worse_classes=int((classes[:, j] < -EPSILON).sum()),
            ci_low=low, ci_high=high, simultaneous_low=simultaneous_low,
            simultaneous_high=simultaneous_high, bonferroni_m=m,
            bootstrap_valid=count, status=status, worst_omission=worst[j], omitted_at_min=which[j]))
    return rows
