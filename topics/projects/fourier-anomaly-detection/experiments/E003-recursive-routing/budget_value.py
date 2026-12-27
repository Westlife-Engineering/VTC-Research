"""R109: paired value of a 72 -> 192 prefix extension on development A."""
from fractions import Fraction
from itertools import product
import math
from numbers import Real

import numpy as np

import paired as p
from paired import check


TABLES = ("products", "standardized", "leave_product", "counts", "thresholds")
KINDS = ("normal", "tiny", "other")
BRANCHES = ("L", "H")
COLUMNS = {"actual": ("short", "long"), "always_L": ("ls", "ll"), "always_H": ("hs", "hl")}
ACTIONS = (*COLUMNS, "balanced")
MODES = ("own", "fixed_long", "signed_score")


def _index(items):
    ids, groups = {}, {}
    for r in items:
        p.identifiers(r)
        i, role = r["id"], r["role"]
        check(i not in ids and role in ("A", "calibration"), "duplicate ID or wrong role")
        check(role == "A" or not r["label"], "positive calibration")
        scope = (*p.product(r), role)
        check(groups.setdefault(r["group_id"], scope) == scope, "group crosses product or role")
        check(r["branch"] in BRANCHES, "unknown gate branch")
        for a, b in COLUMNS.values():
            for value in (r[a], r[b]):
                check(isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value),
                      "non-finite or invalid score")
        s, l = COLUMNS["always_"+r["branch"]]
        check((r["short"], r["long"]) == (r[s], r[l]), "actual score does not follow frozen action")
        ids[i] = r
    parts = p.bucket([ids[i] for i in sorted(ids)], lambda r: (*p.product(r), r["role"]))
    ev = {(d, k) for d, k, role in parts if role == "A"}
    cal = {(d, k) for d, k, role in parts if role == "calibration"}
    check(ev and ev == cal, "empty or unmatched A and calibration products")
    return parts, p.bucket(sorted(ev), lambda key: key[0])


def _weights(rows, rng, reps):
    if reps == p.REPS:
        return p.weights(rows, rng)[0][:p.BASE]
    # Synthetic checks with a different draw count. Same strata and group order.
    groups, strata = p.grouped(rows)
    w = np.ones((1+reps, len(rows)), dtype=np.int32)
    for key in sorted(strata):
        gs = strata[key]
        if len(gs) > 1:
            n = len(gs)
            draws = rng.integers(n, size=(reps, n)) + n*np.arange(reps)[:, None]
            counts = np.bincount(draws.ravel(), minlength=reps*n).reshape(reps, n)
            for j, g in enumerate(gs):
                w[1:, groups[g]] = counts[:, j, None]
    return w


def _counts(groups, mask, short_ok, long_ok):
    gain = mask & ~short_ok & long_ok
    loss = mask & short_ok & ~long_ok
    return dict(n=int(mask.sum()), groups=len(set(groups[mask])),
                short_wrong=int((mask & ~short_ok).sum()), long_wrong=int((mask & ~long_ok).sum()),
                rescued=int(gain.sum()), lost=int(loss.sum()),
                changed_groups=len(set(groups[gain | loss])),
                both_right=int((mask & short_ok & long_ok).sum()),
                oracle_wrong=int((mask & ~short_ok & ~long_ok).sum()))


def _diagnose(ds, name, rows, cal, rngs, reps, out):
    w, wc = (_weights(r, rng, reps) for r, rng in zip((rows, cal), rngs))
    y = np.array([r["label"] for r in rows], bool)
    groups = np.array([r["group_id"] for r in rows])
    sizes = np.array([p.label(r) for r in rows])
    branches = np.array([r["branch"] for r in rows])
    masks, support = {}, {}
    for kind in KINDS:
        mask = sizes == kind
        masks[kind, "all"] = mask
        info = {}
        for side in BRANCHES:
            part = mask & (branches == side)
            masks[kind, side] = part
            info["n_"+side] = int(part.sum())
            info["groups_"+side] = len(set(groups[part]))
        info["groups_union"] = len(set(groups[mask]))
        support[kind] = info

    # Values include point in row zero, followed by the jointly paired draws.
    # Exact point fractions prevent a zero net count becoming a sign reversal.
    values, exact = {}, {}
    for action, fields in COLUMNS.items():
        short, long = np.array([[r[k] for r in rows] for k in fields], float)
        cuts = [p.thresholds(np.array([r[k] for r in cal], float), wc) for k in fields]
        check(all(np.isfinite(v).all() for v in cuts), "empty calibration draw")
        out["thresholds"].append(dict(dataset=ds, product=name, action=action, n=len(cal),
            groups=len({r["group_id"] for r in cal}), n_L=sum(r["branch"] == "L" for r in cal),
            n_H=sum(r["branch"] == "H" for r in cal), short=float(cuts[0][0]), long=float(cuts[1][0]),
            shift=float(cuts[1][0]-cuts[0][0])))
        long_ok = (long > cuts[1][:, None]) == y
        for mode in MODES:
            if mode == "signed_score":
                change = (long-short)*np.where(y, 1., -1.)
                check(np.isfinite(change).all(), "unrepresentable score difference")
            else:
                cutoff = cuts[0] if mode == "own" else cuts[1]
                short_ok = (short > cutoff[:, None]) == y
                change = long_ok.astype(np.int8) - short_ok.astype(np.int8)
                for (kind, side), mask in masks.items():
                    out["counts"].append(dict(dataset=ds, scope="product", product=name, kind=kind,
                        branch=side, action=action, mode=mode, **_counts(groups, mask, short_ok[0], long_ok[0])))
            for kind, side in product(KINDS, BRANCHES):
                mask = masks[kind, side]
                key = kind, action, mode, side
                weight = w[:, mask]
                mass = weight.sum(1)
                if mode == "signed_score":
                    num = (weight*change[mask]).sum(1)
                    value = sum((Fraction(float(z)) for z in change[mask]), Fraction())
                else:
                    num = 100*(weight*change[:, mask]).sum(1)
                    value = Fraction(int(num[0]))
                values[key] = p.divide(num, mass)
                exact[key] = value / int(mass[0]) if mass[0] else None
    for kind, mode, side in product(KINDS, MODES, BRANCHES):
        key = kind, "balanced", mode, side
        a, b = ((kind, "always_"+u, mode, side) for u in BRANCHES)
        values[key] = (values[a]+values[b])/2
        exact[key] = None if exact[a] is None else (exact[a]+exact[b])/2
    return dict(name=name, values=values, exact=exact, support=support)


def _interval(draws, point):
    if point is None:
        check(not np.isfinite(draws).any(), "missing point with supported draws")
    else:
        check(math.isclose(draws[0], float(point), abs_tol=1e-10, rel_tol=1e-12), "point mismatch")
    keep = draws[1:][np.isfinite(draws[1:])]
    lo, hi = (map(float, np.percentile(keep, (2.5, 97.5))) if len(keep) else (None, None))
    return dict(point=float(point) if point is not None else None, lo=lo, hi=hi, valid=len(keep),
                reps=len(draws)-1, incomplete=len(keep) != len(draws)-1,
                degenerate=bool(len(keep) and lo == hi))


def _effects(out, meta, records, reps, *, pooled):
    kind, action, mode = (meta[k] for k in ("kind", "action", "mode"))
    sides, exact = [], []
    for side in BRANCHES:
        key = kind, action, mode, side
        if records:
            draws = sum(r["values"][key] for r in records)/len(records)
            points = [r["exact"][key] for r in records]
            value = None if None in points else sum(points)/len(points)
        else:
            draws, value = np.full(reps+1, np.nan), None
        sides.append(draws)
        exact.append(value)
    if pooled:
        # Fix the support of BOTH branches jointly for all three summaries.
        valid = np.isfinite(sides[0]) & np.isfinite(sides[1])
        for z in sides:
            z[~valid] = np.nan
    diff = None if None in exact else exact[0]-exact[1]
    table = "standardized" if pooled else "products"
    for tag, draws, point in zip((*BRANCHES, "L-H"), (*sides, sides[0]-sides[1]), (*exact, diff)):
        out[table].append(dict(**meta, contrast=tag, **_interval(draws, point)))
    if pooled and records:
        for r in records:
            a, b = (r["exact"][kind, action, mode, side] for side in BRANCHES)
            rest = len(records)-1
            without = (diff*len(records)-(a-b))/rest if rest else None
            out["leave_product"].append(dict(**meta, contrast="L-H", removed=r["name"],
                remaining=rest, original=float(diff), point=float(without) if rest else None,
                reversal=bool(diff*without < 0) if rest else None,
                to_zero=bool(diff and without == 0) if rest else None))


def _aggregate(out, ds, records, reps):
    for kind in KINDS:
        shared = [r for r in records if all(r["support"][kind]["n_"+u] for u in BRANCHES)]
        totals = {key: sum(r["support"][kind][key] for r in shared) for key in records[0]["support"][kind]}
        def sparse(r):
            return min(r["support"][kind]["groups_"+u] for u in BRANCHES) < 2
        for action, mode in product(ACTIONS, MODES):
            meta = dict(dataset=ds, kind=kind, action=action, mode=mode,
                        unit="score" if mode == "signed_score" else "pp")
            for r in records:
                info = r["support"][kind]
                m = dict(**meta, product=r["name"], **info, common=bool(info["n_L"] and info["n_H"]),
                         sparse=sparse(r))
                _effects(out, m, [r], reps, pooled=False)
            m = dict(**meta, products_total=len(records), products_common=len(shared),
                     insufficient=not shared, sparse_products=sum(map(sparse, shared)), **totals)
            _effects(out, m, shared, reps, pooled=True)


def _pool_counts(out):
    rows = out["counts"]
    keys = ("dataset", "kind", "branch", "action", "mode")
    fields = tuple(k for k in rows[0] if k not in (*keys, "scope", "product"))
    for key, cells in p.bucket(rows, lambda r: tuple(r[k] for k in keys)).items():
        rows.append(dict(cells[0], scope="dataset", product="",
                         **{f: sum(c[f] for c in cells) for f in fields}))
    for r in rows:
        r["net"] = r["rescued"]-r["lost"]
        r["disagree"] = r["rescued"]+r["lost"]
        check(r["net"] == r["short_wrong"]-r["long_wrong"]
              and r["n"] == r["both_right"]+r["oracle_wrong"]+r["disagree"]
              and r["oracle_wrong"] == r["short_wrong"]-r["rescued"] == r["long_wrong"]-r["lost"],
              "transition accounting")


def evaluate(items, *, seed=42, reps=2000):
    """Conditional extension value, always evaluated on the original gate strata."""
    check(type(reps) is int and reps > 0 and type(seed) is int and seed >= 0, "invalid seed or reps")
    try:
        parts, datasets = _index(items)
    except KeyError as error:
        raise ValueError(f"missing item field {error}") from error
    out = {key: [] for key in TABLES}
    rngs = [np.random.default_rng(z) for z in np.random.SeedSequence(seed).spawn(2)]
    for ds, keys in datasets.items():
        records = [_diagnose(ds, prod, parts[ds, prod, "A"], parts[ds, prod, "calibration"],
                             rngs, reps, out) for _, prod in keys]
        _aggregate(out, ds, records, reps)
    _pool_counts(out)
    return out
