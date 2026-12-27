"""R110 paired contrasts on A. Donor calls have no defect ground truth."""
from fractions import Fraction
from itertools import product
import math
from numbers import Real

import numpy as np

import paired as p
from paired import check


TABLES = ("contrasts", "transitions", "products", "leave_product", "thresholds")
CONTENTS = ("Q", "D0", "D1")
FIELDS = (("qR", "qM"), ("d0R", "d0M"), ("d1R", "d1M"))
KINDS = ("normal", "tiny", "other", "anomaly")
MODES = ("score", "own", "common_M", "q_cuts")
EVENTS = {"rescue": 1, "loss": -1, "tie": 0}


def _index(items):
    ids, groups = {}, {}
    for row in items:
        p.identifiers(row)
        i, role = row["id"], row["role"]
        check(i not in ids and role in ("A", "calibration"), "duplicate id or invalid role")
        check(role == "A" or not row["label"], "positive calibration")
        scope = (*p.product(row), role)
        check(groups.setdefault(row["group_id"], scope) == scope, "group crossing product or role")
        check(row["branch"] in ("L", "H") and type(row["same_layout"]) is bool, "layout metadata")
        for r, m in FIELDS:
            for x in (row[r], row[m]):
                check(isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x),
                      "invalid carrier score")
            check(not row["same_layout"] or row[r] == row[m], "score drift at identical layout")
        ids[i] = row
    parts = p.bucket([ids[i] for i in sorted(ids)], lambda r: (*p.product(r), r["role"]))
    ev = {(ds, name) for ds, name, role in parts if role == "A"}
    cal = {(ds, name) for ds, name, role in parts if role == "calibration"}
    check(ev and ev == cal, "empty or unmatched A and calibration products")
    return parts, p.bucket(sorted(ev), lambda x: x[0])


def _weights(rows, rng, reps):
    if reps == p.REPS:
        return p.weights(rows, rng)[0][:p.BASE]
    # Only for alternate draw counts in synthetic checks. Match paired.weights.
    groups, strata = p.grouped(rows)
    w = np.ones((1+reps, len(rows)), np.int32)
    for key in sorted(strata):
        gs = strata[key]
        n = len(gs)
        if n > 1:
            draw = rng.integers(n, size=(reps, n)) + n*np.arange(reps)[:, None]
            counts = np.bincount(draw.ravel(), minlength=n*reps).reshape(reps, n)
            for j, g in enumerate(gs):
                w[1:, groups[g]] = counts[:, j, None]
    return w


def _masks(rows):
    kinds = np.array([p.label(r) for r in rows])
    return {k: kinds != "normal" if k == "anomaly" else kinds == k for k in KINDS}


def _scores(rows):
    return np.array([[[r[f] for r in rows] for f in pair] for pair in FIELDS], float)


def _alarm_delta(scores, cuts):
    """Unsigned R minus M, shape (content, draw, image)."""
    a = scores[:, 0, None, :] > cuts[:, 0, :, None]
    b = scores[:, 1, None, :] > cuts[:, 1, :, None]
    return a.astype(np.int8)-b.astype(np.int8)


def _one(ds, name, rows, cal, rngs, reps, out):
    w, wc = (_weights(r, rng, reps) for r, rng in zip((rows, cal), rngs))
    scores, c = _scores(rows), _scores(cal)
    cuts = np.array([[p.thresholds(x, wc) for x in pair] for pair in c])
    check(np.isfinite(cuts).all(), "invalid calibration draws")
    for j, content in enumerate(CONTENTS):
        r, m = map(float, cuts[j, :, 0])
        out["thresholds"].append(dict(dataset=ds, product=name, content=content, n=len(cal),
            groups=len({x["group_id"] for x in cal}), n_same=sum(x["same_layout"] for x in cal),
            r=r, m=m, r_minus_m=r-m, r_ties=int((c[j, 0] == r).sum()), m_ties=int((c[j, 1] == m).sum()),
            r_above=int((c[j, 0] > r).sum()), m_above=int((c[j, 1] > m).sum())))
    common = np.repeat(cuts[:, 1:2, :1], 2, axis=1)
    q_cuts = np.repeat(cuts[:1, :, :1], 3, axis=0)
    values = dict(score=(scores[:, 0]-scores[:, 1])[:, None, :],
                  own=_alarm_delta(scores, cuts), common_M=_alarm_delta(scores, common),
                  q_cuts=_alarm_delta(scores, q_cuts))
    check(np.isfinite(values["score"]).all(), "non-finite carrier difference")
    check(np.array_equal(values["q_cuts"][0, 0], values["own"][0, 0]), "Q cutoff drift")
    same = np.array([x["same_layout"] for x in rows])
    check(not values["common_M"][:, 0, same].any(), "common cut flip on same layout")
    masks = _masks(rows)
    groups = np.array([x["group_id"] for x in rows])
    mass, totals, exact, support = {}, {}, {}, {}
    for kind, mask in masks.items():
        wt = w[:, mask]
        mass[kind] = wt.sum(1)
        support[kind] = len(set(groups[mask]))
        for mode, v in values.items():
            ww = wt if mode in ("score", "own") else wt[:1]
            num = (v[:, :, mask]*ww[None, :, :]).sum(2)
            if mode == "score":
                sums = [sum((Fraction(float(x)) for x in col), Fraction()) for col in v[:, 0][:, mask]]
            else:
                num *= 100
                sums = [Fraction(int(x)) for x in num[:, 0]]
            totals[kind, mode] = num
            exact[kind, mode] = sums
    return dict(name=name, rows=rows, mass=mass, support=support, totals=totals, exact=exact,
                alarm={k: values[k][:, 0, :].copy() for k in MODES[1:]})


def _sign(kind):
    return -1 if kind == "normal" else 1


def _point(q, d, n, sign):
    raw = (q/n, d/n, (q-d)/n) if n else (None,)*3
    result = {}
    for key, x in zip(("q", "d", "delta"), raw):
        result[key] = float(x) if n else None
        result["fav_"+key] = sign*float(x) if n else None
    return result


def _bounds(draws, sign):
    valid = np.isfinite(draws[0, 1:])
    check(np.all(np.isfinite(draws[:, 1:]) == valid), "inconsistent paired support")
    result = dict(reps=len(valid), valid=int(valid.sum()) if len(valid) else None)
    for key, v in zip(("q", "d", "delta"), draws):
        lo, hi = (map(float, np.percentile(v[1:][valid], [2.5, 97.5])) if valid.any() else (None, None))
        result[key+"_lo"], result[key+"_hi"] = lo, hi
        a, b = (-hi, -lo) if sign < 0 and lo is not None else (lo, hi)
        result["fav_"+key+"_lo"], result["fav_"+key+"_hi"] = a, b
    return result


def _summarize(ds, records, out):
    for kind, mode, j in product(KINDS, MODES, (1, 2)):
        sign = _sign(kind)
        key = kind, mode
        meta = dict(dataset=ds, kind=kind, donor=CONTENTS[j], mode=mode,
                    unit="score" if mode == "score" else "pp")
        num = sum(r["totals"][key][[0, j]] for r in records)
        mass = sum(r["mass"][kind] for r in records)[:num.shape[1]]
        pooled = p.divide(num, mass)
        draws = np.vstack([pooled, pooled[0]-pooled[1]])
        q, d = (sum(r["exact"][key][k] for r in records) for k in (0, j))
        n = int(mass[0])
        groups = sum(r["support"][kind] for r in records)
        point = _point(q, d, n, sign)
        if n:
            check(np.allclose(draws[:, 0], [point[k] for k in ("q", "d", "delta")],
                              rtol=1e-12, atol=1e-10), "point disagreement")
        out["contrasts"].append(dict(**meta, n=n, groups=groups, **point, **_bounds(draws, sign)))
        for r in records:
            n0 = int(r["mass"][kind][0])
            g0 = r["support"][kind]
            q0, d0 = (r["exact"][key][k] for k in (0, j))
            out["products"].append(dict(**meta, product=r["name"], n=n0, groups=g0,
                                         **_point(q0, d0, n0, sign)))
            remaining = n-n0
            delta = (q-q0)-(d-d0)
            out["leave_product"].append(dict(**meta, removed=r["name"], n=remaining, groups=groups-g0,
                original=point["delta"], reversal=bool((q-d)*delta < 0) if remaining else None,
                to_zero=bool(q != d and delta == 0) if remaining else None,
                **_point(q-q0, d-d0, remaining, sign)))


def _cross(q, d, other, orig, ref, groups):
    """Exact three-state table and matched-event counts on the same images."""
    grid = {a+"_"+b: int(((q == s) & (d == t)).sum())
            for a, s in EVENTS.items() for b, t in EVENTS.items()}
    check(sum(grid.values()) == len(q), "transition denominator")
    info = dict(n=len(q), groups=len(set(groups)), q_rescued=int((q == 1).sum()),
                q_lost=int((q == -1).sum()), q_tied=int((q == 0).sum()),
                q_changed_groups=len(set(groups[q != 0])),
                d_positive=int((d == 1).sum()), d_negative=int((d == -1).sum()))
    for name, v in (("rescue", 1), ("loss", -1)):
        same = (q == v) & (d == v)
        rev = (q == v) & (d == -v)
        info["both_"+name] = int((same & (other == v)).sum())
        info["both_reverse_"+name] = int((rev & (other == -v)).sum())
        # Fixed cohort of exact matches under the two original own-cut pairs.
        primary = (orig == v) & (ref == v)
        info["own_match_"+name] = int(primary.sum())
        info["retained_"+name] = int((primary & same).sum())
    return dict(**info, **grid)


def _transitions(ds, records, out):
    rows = [x for r in records for x in r["rows"]]
    groups = np.array([x["group_id"] for x in rows])
    branches = np.array([x["branch"] for x in rows])
    same = np.array([x["same_layout"] for x in rows])
    calls = {k: np.hstack([r["alarm"][k] for r in records]) for k in MODES[1:]}
    totals = {(x["kind"], x["mode"], x["donor"]): x for x in out["contrasts"] if x["dataset"] == ds}
    policies = (("own", "own"), ("common_M", "own"), ("common_M", "common_M"), ("q_cuts", "own"))
    for kind, mask in _masks(rows).items():
        sign = _sign(kind)
        for side, layout in product(("*", "L", "H"), ("*", True, False)):
            ix = mask.copy()
            if side != "*":
                ix &= branches == side
            if layout != "*":
                ix &= same == layout
            selected = {k: sign*v[:, ix] for k, v in calls.items()}
            for (mode, policy), j in product(policies, (1, 2)):
                q = selected[policy][0]
                d, other = selected[mode][j], selected[mode][3-j]
                orig = selected["own"]
                cell = _cross(q, d, other, orig[0], orig[j], groups[ix])
                if side == layout == "*" and (mode != "common_M" or policy == "common_M"):
                    target = totals[kind, mode, CONTENTS[j]]
                    check(cell["n"] == target["n"], "pooled transition support")
                    if cell["n"]:
                        q_net = cell["q_rescued"]-cell["q_lost"]
                        d_net = cell["d_positive"]-cell["d_negative"]
                        check(math.isclose(100*(q_net-d_net)/cell["n"], target["fav_delta"],
                                           abs_tol=1e-10), "pooled transition direction")
                out["transitions"].append(dict(dataset=ds, kind=kind, branch=side, same_layout=layout,
                    donor=CONTENTS[j], mode=mode, q_policy=policy, **cell))


def evaluate(items, *, seed=42, reps=2000):
    """Return five flat tables, never IDs. Resample original A and calibration groups."""
    check(type(seed) is int and seed >= 0 and type(reps) is int and reps > 0, "invalid seed or reps")
    try:
        parts, datasets = _index(items)
    except KeyError as error:
        raise ValueError(f"missing field {error}") from error
    rngs = [np.random.default_rng(x) for x in np.random.SeedSequence(seed).spawn(2)]
    out = {k: [] for k in TABLES}
    for ds, keys in datasets.items():
        records = [_one(ds, name, parts[ds, name, "A"], parts[ds, name, "calibration"],
                        rngs, reps, out) for _, name in keys]
        _summarize(ds, records, out)
        _transitions(ds, records, out)
    return out
