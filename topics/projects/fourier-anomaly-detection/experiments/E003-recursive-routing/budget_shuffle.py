"""R109. Paired, group-preserving randomization of 72 vs 192 rows, in memory."""
from __future__ import annotations

from collections import defaultdict
from math import isfinite, lcm
from numbers import Integral, Real

import numpy as np


DIRECTIONS = ("H_short", "L_short", "all_short", "all_long")
SHUFFLES = ("A", "calibration", "both")
METRICS = ("tiny_recall", "recall", "fpr")
_SIGN = np.array([1, 1, -1], dtype=np.int64)
_BATCH = 128


def _check(test, message):
    if not test:
        raise ValueError(message)


def _index(items):
    _check(isinstance(items, list) and items, "expected a nonempty row list")
    seen, owners, buckets = set(), {}, defaultdict(lambda: defaultdict(list))
    for r in items:
        _check(isinstance(r, dict) and all(isinstance(r.get(k), str) and r[k]
               for k in ("id", "dataset", "product", "group_id")), "invalid identity")
        name, g, role = r["id"], r["group_id"], r.get("role")
        pair = r["dataset"], r["product"]
        _check(role in ("A", "calibration") and r.get("branch") in ("L", "H"), "scope")
        _check(name not in seen and owners.setdefault(g, (pair, role)) == (pair, role),
               "duplicate ID or group leakage")
        seen.add(name)
        y, t = r.get("label"), r.get("tiny")
        _check(isinstance(y, Integral) and not isinstance(y, bool) and y in (0, 1)
               and isinstance(t, (bool, np.bool_)) and (y or not t)
               and (role == "A" or not y), "invalid label, tiny or calibration")
        for k in ("short", "long"):
            _check(isinstance(r.get(k), Real) and not isinstance(r[k], bool)
                   and isfinite(r[k]), "invalid score")
        buckets[pair][role].append(r)
    for sides in buckets.values():
        _check(set(sides) == {"A", "calibration"}, "unpaired product")
        for side in sides.values():
            side.sort(key=lambda r: (r["group_id"], r["id"]))
    return buckets


def _draw(records, draws, rng):
    """Rows sorted by group_id, id. Only IDs and the original K vector enter."""
    groups = defaultdict(list)
    for i, r in enumerate(records):
        groups[r["group_id"]].append(i)
    by_size = defaultdict(list)
    for g in sorted(groups):
        by_size[len(groups[g])].append(groups[g])
    observed = np.array([r["branch"] == "H" for r in records], bool)
    randomized = np.empty((draws, len(records)), bool)
    audit = []
    for size, rows in sorted(by_size.items()):
        ix = np.array(rows, dtype=np.int64)
        vectors = observed[ix]
        n, short = vectors.size, int(vectors.sum())
        distinct = len(np.unique(vectors, axis=0))
        moved_rows = moved_groups = unchanged_draws = 0
        for i in range(0, draws, _BATCH):
            b = min(draws-i, _BATCH)
            # Even homogeneous strata use the same random stream. No conditioning
            # on outcomes, label composition, group purity or the number of Hs.
            perm = rng.permuted(np.broadcast_to(np.arange(len(rows)), (b, len(rows))), axis=1)
            sampled = vectors[perm]
            _check(np.all(sampled.sum(axis=1) == vectors.sum(axis=0)), "slot budget changed")
            randomized[i:i+b, ix] = sampled
            changed = sampled != vectors
            moved_rows += int(changed.sum())
            any_move = changed.any(axis=2)
            moved_groups += int(any_move.sum())
            unchanged_draws += int((~any_move.any(axis=1)).sum())
        _check(distinct > 1 or moved_rows == 0, "movement in a fixed stratum")
        audit.append(dict(size=size, groups=len(rows), n=n, vectors=distinct,
                          movable=int(distinct > 1),
                          fixed_reason=("single_group" if len(rows) == 1 else
                                        "identical_vectors" if distinct == 1 else ""),
                          H_short=short, L_short=n-short,
                          H_short_tokens=192*n-120*short, L_short_tokens=72*n+120*short,
                          draws=draws, unchanged_draws=unchanged_draws,
                          moved_mean=moved_rows/draws, moved_groups_mean=moved_groups/draws))
    _check(np.all(randomized.sum(axis=1) == observed.sum()), "role budget changed")
    return observed, randomized, audit


def _masks(rows):
    pos = np.array([r["label"] for r in rows], bool)
    return np.stack(([r["tiny"] for r in rows], pos, ~pos))


def _scores(rows):
    return tuple(np.array([r[k] for r in rows], np.float64) for k in ("short", "long"))


def _observed(a, c, da, dc, masks):
    selected = np.where(da, *a)
    normal = np.where(dc, *c)
    n, m = len(selected), len(normal)
    cut = float(np.sort(normal)[m - m//20 - 1])
    alert = selected > cut
    fp = int((normal > cut).sum())
    _check(fp <= m//20, "calibration count")
    row = dict(n=n, cal_n=m, short_A=int(da.sum()), short_calibration=int(dc.sum()),
               tokens_A=int(192*n-120*da.sum()), tokens_calibration=int(192*m-120*dc.sum()),
               cal_fp=fp, cal_ties=int((normal == cut).sum()), cut=cut,
               tiny=int(masks[0].sum()), positive=int(masks[1].sum()), normal=int(masks[2].sum()))
    count = (masks & alert).sum(axis=1, dtype=np.int64)
    row.update(zip(("tiny_tp", "tp", "fp"), map(int, count)))
    return row, alert, count, selected


def _transitions(truth, random, masks):
    """[draw, metric, statistic], statistics are raw numerator, rescue, loss."""
    out = np.empty((len(random), 3, 3), np.int64)
    up, down = truth & ~random, ~truth & random
    for j, mask in enumerate(masks):
        out[:, j, 0] = (random & mask).sum(axis=1)
        rescued, lost = (up, down) if _SIGN[j] > 0 else (down, up)
        out[:, j, 1] = (rescued & mask).sum(axis=1)
        out[:, j, 2] = (lost & mask).sum(axis=1)
    return out


def _simulate(a, c, a_draw, c_draw, masks, fixed):
    """All directions and all three randomization arms use the same draw index."""
    draws, m = len(a_draw), len(c[0])
    k = m - m//20 - 1
    out = np.empty((2, 3, draws, 3, 3), np.int64)
    for direction in range(2):
        actual, truth, count, original = fixed[direction]
        for i in range(0, draws, _BATCH):
            s = slice(i, i+_BATCH)
            da, dc = a_draw[s], c_draw[s]
            if direction:
                da, dc = ~da, ~dc
            score = np.where(da, *a)
            normal = np.where(dc, *c)
            normal.partition(k, axis=1)
            cut = normal[:, k:k+1]
            _check(np.all((normal > cut).sum(axis=1) <= m//20), "random calibration count")
            # Use the *unshuffled* query scores, not its binary calls, when
            # only calibration changes. The resulting threshold may move either way.
            for j, calls in enumerate((score > actual["cut"], original > cut, score > cut)):
                z = _transitions(truth, calls, masks)
                _check(np.array_equal(z[:, :, 1]-z[:, :, 2], (count-z[:, :, 0])*_SIGN),
                       "unbalanced rescue/loss counts")
                out[direction, j, s] = z
    return out


def _effects(observed, z, den):
    """True minus random, oriented as improvements. Compare exact integer signs."""
    delta = (observed - z[:, :, 0]) * _SIGN
    values = [(delta[:, j], int(n)) for j, n in enumerate(den)]
    if np.all(den > 0):
        common = lcm(*map(int, den))
        if 3*common*len(z) > np.iinfo(np.int64).max:
            raise OverflowError("too many observations for exact joint tail arithmetic")
        values.append((delta @ (common // den), 3*common))
    else:
        values.append((None, 0))
    return values


def _pp(delta, divisor):
    return 100*int(delta.sum())/(len(delta)*divisor) if divisor else None


def _tails(delta, divisor):
    names = ("benefit_q025_pp", "benefit_median_pp", "benefit_q975_pp",
             "p_true_better", "p_true_worse", "tied_draws")
    if not divisor:
        return dict.fromkeys(names)
    n = len(delta)
    q = np.percentile(delta, [2.5, 50, 97.5]) * (100/divisor)
    return dict(zip(names, (*map(float, q), (1+int((delta <= 0).sum()))/(1+n),
                            (1+int((delta >= 0).sum()))/(1+n), int((delta == 0).sum()))))


def _sensitivity(row, omitted, j, table):
    """Use the same random draws, subtracting the omitted product from each."""
    baseline = row["benefit_pp"]
    valid, reversals = [], 0
    for name, effects in omitted:
        value = _pp(*effects[j])
        reverse = None
        if value is not None and baseline is not None:
            valid.append((value, name))
            reverse = int((value < 0 < baseline) or (baseline < 0 < value))
            reversals += reverse
        table.append(dict(dataset=row["dataset"], direction=row["direction"],
                          shuffle=row["shuffle"], omitted=name, metric=row["metric"],
                          full_benefit_pp=baseline, benefit_pp=value, reversed=reverse))
    # Most adverse to the observed direction, with product-name tie breaking.
    counter = (min(valid, key=lambda x: (x[0] if baseline >= 0 else -x[0], x[1]))
               if valid else (None, None))
    row.update(valid_omissions=len(valid), reversed_omissions=reversals,
               counter_omitted=counter[1], counter_benefit_pp=counter[0])


def _summarize(ds, products, result):
    for direction in DIRECTIONS:
        cells = [row for row in result["products"]
                 if row["dataset"] == ds and row["direction"] == direction]
        result["actual"].append(dict(dataset=ds, direction=direction, products=len(cells),
            **{k: sum(v[k] for v in cells) for k in cells[0]
               if k not in ("dataset", "product", "direction", "cut")}))
    den = sum(v[0] for v in products.values())
    actual = sum(v[1] for v in products.values())
    total = sum(v[2] for v in products.values())
    for di, direction in enumerate(DIRECTIONS[:2]):
        truth = actual[di]
        for si, shuffle in enumerate(SHUFFLES):
            z = total[di, si]
            effects = _effects(truth, z, den)
            omitted = [(product, _effects(truth-count[di], z-sim[di, si], den-n))
                       for product, (n, count, sim) in products.items()]
            for j, metric in enumerate((*METRICS, "equal_net")):
                delta, divisor = effects[j]
                row = dict(dataset=ds, direction=direction, shuffle=shuffle, metric=metric,
                           draws=len(z), benefit_pp=_pp(delta, divisor), **_tails(delta, divisor))
                _sensitivity(row, omitted, j, result["leave_one"])
                if j == 3:
                    row.update(tiny=int(den[0]), positive=int(den[1]), normal=int(den[2]))
                    result["net"].append(row)
                    continue
                random, rescue, loss = z[:, j, :].T
                observed = int(truth[j])
                lo, mid, hi = np.percentile(random, [2.5, 50, 97.5])
                row.update(n=int(den[j]), observed=observed, random_mean=float(random.mean()),
                           random_q025=float(lo), random_median=float(mid), random_q975=float(hi),
                           observed_minus_mean=float((observed-random).mean()),
                           rescue_mean=float(rescue.mean()), loss_mean=float(loss.mean()),
                           p_random_le=(1+int((random <= observed).sum()))/(1+len(z)) if divisor else None,
                           p_random_ge=(1+int((random >= observed).sum()))/(1+len(z)) if divisor else None)
                result["metrics"].append(row)


def evaluate(items, *, draws=999, seed=42):
    """Return JSON-ready tables only. K is shuffled, never the underlying action."""
    for value, low in ((draws, 1), (seed, 0)):
        _check(isinstance(value, Integral) and not isinstance(value, bool) and value >= low,
               "invalid draws/seed")
    draws = int(draws)
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    result = {k: [] for k in ("actual", "products", "strata", "metrics", "net", "leave_one")}
    buckets = _index(items)
    for ds in sorted({k[0] for k in buckets}):
        products = {}
        for _, name in sorted(k for k in buckets if k[0] == ds):
            rows = buckets[ds, name]
            assignment = {}
            for role in ("A", "calibration"):
                original, random, audit = _draw(rows[role], draws, rng)
                assignment[role] = original, random
                for v in audit:
                    result["strata"].append(dict(dataset=ds, product=name, role=role, **v))
            da, a_draw = assignment["A"]
            dc, c_draw = assignment["calibration"]
            a, c = _scores(rows["A"]), _scores(rows["calibration"])
            masks = _masks(rows["A"])
            fixed = []
            for direction, qa, qc in zip(DIRECTIONS, (da, ~da, np.ones_like(da), np.zeros_like(da)),
                                         (dc, ~dc, np.ones_like(dc), np.zeros_like(dc)), strict=True):
                record = _observed(a, c, qa, qc, masks)
                result["products"].append(dict(dataset=ds, product=name, direction=direction, **record[0]))
                fixed.append(record)
            simulation = _simulate(a, c, a_draw, c_draw, masks, fixed)
            products[name] = (masks.sum(axis=1, dtype=np.int64),
                              np.stack([obs[2] for obs in fixed[:2]]), simulation)
        _summarize(ds, products, result)
    return result
