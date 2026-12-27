"""R23 sensitivity to dependence between a recipient and its selection donor."""
from collections import Counter, defaultdict
import math
from numbers import Real

import numpy as np


CANDIDATE, REFERENCE = ARMS = ("r23_swap", "c18_p_j")
METRICS = ("tiny_recall", "recall", "fpr")
ROLES = ("A", "calibration")


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _strata(samples, donors, scores):
    _check(samples and samples.keys() == donors.keys() and set(donors.values()) == samples.keys(),
           "expected one full donor permutation")
    _check(set(scores) == set(ARMS), "bad R23 arms")
    for arm in ARMS:
        _check(scores[arm].keys() == samples.keys(), f"incomplete scores for {arm}")
        _check(all(isinstance(s, Real) and not isinstance(s, bool) and math.isfinite(s)
                   for s in scores[arm].values()), f"bad score for {arm}")
    groups, keys = {}, {}
    by_key = defaultdict(list)
    for sid in sorted(samples):
        r = samples[sid]
        _check(r.get("id") == sid and all(isinstance(r.get(k), str) and r[k]
               for k in ("id", "group_id", "dataset", "product")), "bad sample identifiers")
        key = r["dataset"], r["product"], r.get("role")
        _check(key[2] in ROLES and type(r.get("label")) is int and r["label"] in (0, 1)
               and type(r.get("tiny")) is bool and (r["label"] or not r["tiny"])
               and (key[2] == "A" or not r["label"]), f"bad role or label {sid}")
        _check(groups.setdefault(r["group_id"], key) == key, "group crosses strata")
        keys[sid] = key
        by_key[key].append(sid)
    for sid, donor in donors.items():
        _check(keys[sid] == keys[donor], "donor crosses strata")
        _check(samples[sid].get("branch") == samples[donor].get("branch"), "donor crosses branches")
    products = {(ds, p) for ds, p, _ in by_key}
    _check(all((ds, p, role) in by_key for ds, p in products for role in ROLES),
           "A and calibration product sets differ")
    return by_key, sorted(products)


def _components(ids, samples, donors):
    """Close both equivalence relations. Indices refer to the sorted input IDs."""
    index = {sid: i for i, sid in enumerate(ids)}
    parent = list(range(len(ids)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, sid in enumerate(ids):
        g = samples[sid]["group_id"]
        for j in (first.setdefault(g, i), index[donors[sid]]):
            parent[find(i)] = find(j)
    # Number blocks by first member, independent of union order.
    numbers = {}
    membership = np.array([numbers.setdefault(find(i), len(numbers)) for i in range(len(ids))])
    seen, cycles = set(), Counter()
    for sid in ids:
        if sid in seen:
            continue
        j, length = sid, 0
        while j not in seen:
            seen.add(j)
            length += 1
            j = donors[j]
        cycles[length] += 1
    sizes = np.bincount(membership)
    detail = dict(groups=len(first), cycle_sizes=_hist(cycles), **_sizes(sizes))
    return membership, detail


def _hist(counts):
    return {str(k): int(counts[k]) for k in sorted(counts)}


def _sizes(sizes):
    n = int(sizes.sum())
    return dict(images=n, blocks=len(sizes), block_sizes=_hist(Counter(sizes)),
                largest=int(sizes.max(initial=0)),
                effective_blocks=n**2 / int(sizes @ sizes) if n else None)


def _totals(ds, role, rows):
    here = [r for r in rows if (r["dataset"], r["role"]) == (ds, role)]
    sizes, cycles = [], Counter()
    for r in here:
        cycles.update({int(k): v for k, v in r["cycle_sizes"].items()})
        for size, number in r["block_sizes"].items():
            sizes.extend([int(size)] * number)
    return dict(dataset=ds, role=role, groups=sum(r["groups"] for r in here),
                variable_blocks=sum(r["blocks"] for r in here if r["blocks"] > 1),
                cycle_sizes=_hist(cycles), **_sizes(np.array(sizes, np.int64)))


def _weights(membership, rng, reps):
    """Row 0 is the observed sample. Draw one index per original block."""
    n = int(membership.max()) + 1
    w = np.ones((reps + 1, len(membership)), np.int32)
    if n > 1:
        draw = rng.integers(n, size=(reps, n))
        draw += n * np.arange(reps)[:, None]
        count = np.bincount(draw.ravel(), minlength=reps*n).reshape(reps, n)
        w[1:] = count[:, membership]
    return w


def _cutoff(scores, weights):
    order = scores.argsort()
    count = weights[:, order].cumsum(axis=1, dtype=np.int32)
    n = count[:, -1]
    ranks = n - n // 20
    return scores[order[(count >= ranks[:, None]).argmax(1)]]


def _interval(values):
    valid = values[1:][np.isfinite(values[1:])]
    lo, hi = map(float, np.percentile(valid, [2.5, 97.5])) if len(valid) else (None, None)
    return dict(point=float(values[0]) if np.isfinite(values[0]) else None,
                lo=lo, hi=hi, valid=len(valid))


def _support():
    return dict(sizes=[], groups=0, changed_blocks=0, changed_groups=0, variable_blocks=0,
                added=0, removed=0)


def _update(t, mask, membership, groups, alarms):
    sizes = np.bincount(membership[mask])
    sizes = sizes[sizes > 0]
    t["sizes"].extend(sizes)
    t["groups"] += len(set(groups[mask]))
    changed = mask & (alarms[0] != alarms[1])
    t["changed_blocks"] += len(set(membership[changed]))
    t["changed_groups"] += len(set(groups[changed]))
    if membership.max() > 0:
        t["variable_blocks"] += len(sizes)
    t["added"] += int((changed & alarms[0]).sum())
    t["removed"] += int((changed & alarms[1]).sum())


def _pair(ds, num, den, support):
    # Preserve paired.py's order of operations for exact point comparisons.
    rates = 100 * np.divide(num, den[:, None, :], where=den[:, None, :] > 0,
                            out=np.full(num.shape, np.nan))
    pair = dict(dataset=ds, candidate=CANDIDATE, reference=REFERENCE, support={}, transitions={})
    for j, name in enumerate(METRICS):
        pair[name] = _interval(rates[:, 0, j] - rates[:, 1, j])
        t = support[j]
        sizes = _sizes(np.asarray(t.pop("sizes"), dtype=np.int64))
        added, removed = t.pop("added"), t.pop("removed")
        n = sizes["images"]
        _check(n == den[0, j] and added - removed == num[0, 0, j] - num[0, 1, j],
               "inconsistent R23 alarm counts")
        t.update(sizes, numerator={a: int(num[0, k, j]) for k, a in enumerate(ARMS)},
                 denominator=n, step_pp=100/n if n else None)
        pair["support"][name] = t
        rescued, lost = (removed, added) if name == "fpr" else (added, removed)
        pair["transitions"][name] = dict(rescued=rescued, lost=lost, n=n)
    return pair


def analyze(samples, donors, scores, reps=2000, seed=42):
    """Conditional paired block bootstrap, holding the verified donor map fixed."""
    _check(type(reps) is int and reps > 0 and type(seed) is int and seed >= 0,
           "bad resamples or seed")
    strata, products = _strata(samples, donors, scores)
    rng = dict(zip(ROLES, map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))))
    report = dict(candidate=CANDIDATE, reference=REFERENCE, resamples=reps, seed=seed,
                  strata=["dataset", "product", "role"], unit="pp", pairs=[], blocks=[],
                  products=[], totals=[])
    for ds in sorted({d for d, _ in products}):
        num = np.zeros((reps + 1, 2, 3), dtype=np.int64)
        den = np.zeros((reps + 1, 3), dtype=np.int64)
        support = [_support() for _ in METRICS]
        for d, p in products:
            if d != ds:
                continue
            members, weights = {}, {}
            for role in ROLES:
                ids = strata[ds, p, role]
                m, info = _components(ids, samples, donors)
                members[role] = m
                weights[role] = _weights(m, rng[role], reps)
                report["blocks"].append(dict(dataset=ds, product=p, role=role, **info))
            a, cal = (strata[ds, p, r] for r in ROLES)
            y = np.array([samples[i]["label"] for i in a], bool)
            masks = (np.array([samples[i]["tiny"] for i in a]), y, ~y)
            groups = np.array([samples[i]["group_id"] for i in a], dtype=object)
            alarms, thresholds = [], {}
            for j, arm in enumerate(ARMS):
                s = scores[arm]
                cut = _cutoff(np.array([s[i] for i in cal], float), weights["calibration"])
                thresholds[arm] = _interval(cut)
                fired = np.array([s[i] for i in a], float) > cut[:, None]
                alarms.append(fired[0].copy())
                for k, mask in enumerate(masks):
                    num[:, j, k] += (weights["A"][:, mask] * fired[:, mask]).sum(1)
            report["products"].append(dict(dataset=ds, product=p, thresholds=thresholds))
            for k, mask in enumerate(masks):
                den[:, k] += weights["A"][:, mask].sum(1)
                _update(support[k], mask, members["A"], groups, alarms)
        report["pairs"].append(_pair(ds, num, den, support))
        report["totals"].extend(_totals(ds, role, report["blocks"]) for role in ROLES)
    return report
