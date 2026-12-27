"""D115j. Product-balanced score interactions and paired alarm changes on development A."""
from collections import Counter, defaultdict
from fractions import Fraction
import math

import numpy as np

import paired as p
import swap_effects as se


TABLES = ("raw", "leave_one", "alarms", "cuts")
LAYOUTS = {"A": "A192", "U": "uniform"}
KINDS = ("tiny", "other", "anomaly", "normal")
ARMS = [f"a115_{layout}_{op}" for layout in LAYOUTS for op in ("out", "in", "shift", "double")]
ALL = [*LAYOUTS.values(), *ARMS]
PAIRS = []
for layout, base in LAYOUTS.items():
    away, toward, shift, double = [a for a in ARMS if a.startswith(f"a115_{layout}_")]
    PAIRS.extend([(a, base) for a in (away, toward, shift, double)])
    PAIRS.extend([(away, toward), (away, shift), (double, away)])


def _index(data):
    ids, groups = {}, {}
    for r in data:
        p.identifiers(r)
        sid, role = r["id"], r["role"]
        p.check(sid not in ids and role in ("A", "calibration"), "duplicate ID or wrong role")
        key = (*p.product(r), role)
        p.check(groups.setdefault(r["group_id"], key) == key, "group crosses product or role")
        p.check(role == "A" or not r["label"], "positive calibration")
        z = r.get("scores")
        p.check(isinstance(z, dict) and z.keys() == set(ALL) and all(map(se._num, z.values())),
                "missing, unexpected or non-finite score")
        ids[sid] = r
    parts = p.bucket([ids[k] for k in sorted(ids)], lambda r: (*p.product(r), r["role"]))
    ev = {(d, k) for d, k, role in parts if role == "A"}
    cal = {(d, k) for d, k, role in parts if role == "calibration"}
    p.check(ev and ev == cal, "missing products or unmatched calibration")
    return parts, p.bucket(sorted(ev), lambda pair: pair[0])


def _moves(counter, kind, old, new, prefix):
    up = int(np.count_nonzero(~old & new))
    down = int(np.count_nonzero(old & ~new))
    counter[prefix+"rescued"] += down if kind == "normal" else up
    counter[prefix+"lost"] += up if kind == "normal" else down


def _product(out, totals, contrasts, ds, name, rows, cal, rngs, reps):
    # Consume the complete strata in paired.quality order before subsetting.
    w = se._weights(rows, reps, rngs[0])
    wc = se._weights(cal, reps, rngs[1])
    labels = np.array([p.label(r) for r in rows])
    masks = {k: labels != "normal" if k == "anomaly" else labels == k for k in KINDS}
    weights = {k: w[:, mask] for k, mask in masks.items()}
    mass = {k: v.sum(axis=1) for k, v in weights.items()}
    scores, cuts, calls = {}, {}, {}
    for a in ALL:
        scores[a] = np.array([r["scores"][a] for r in rows], np.float64)
        x = np.array([r["scores"][a] for r in cal], np.float64)
        cut = cuts[a] = se._threshold(x, wc)
        calls[a] = scores[a] > cut[:, None]
        out["cuts"].append(dict(dataset=ds, product=name, arm=a, cut=float(cut[0]), cal_n=len(x),
                                cal_fp=int((x > cut[0]).sum()), cal_ties=int((x == cut[0]).sum())))

    for a, b in PAIRS:
        fixed = scores[a] > cuts[b][:, None]
        delta = scores[a] - scores[b]
        p.check(np.isfinite(delta).all(), "invalid paired score change")
        draw, exact = {}, {}
        for k, mask in masks.items():
            wt, den = weights[k], mass[k]
            counts, moves = totals[a, b, k]
            counts[0] += den
            for j, z in enumerate((calls[b], fixed, calls[a]), 1):
                counts[j] += se._weighted(wt, z[:, mask])
            ref, old, own = calls[b][0, mask], fixed[0, mask], calls[a][0, mask]
            _moves(moves, k, ref, own, "")
            _moves(moves, k, ref, old, "fixed_")
            _moves(moves, k, old, own, "cal_")
            if den[0]:
                values = delta[mask]
                draw[k] = p.divide(se._weighted(wt, values), den)
                # Keep cancellation exact for point signs, including leave-one checks.
                exact[k] = sum((Fraction(float(x)) for x in values), Fraction()) / int(den[0])

        if "normal" not in draw:
            continue
        for k in KINDS[:-1]:
            if k in draw:
                acc, points = contrasts[a, b, k]
                acc += draw[k] - draw["normal"]
                points[name] = (exact[k], exact["normal"], int(mass[k][0]), int(mass["normal"][0]))


def _ci(v):
    sample = v[1:][np.isfinite(v[1:])]
    lo, hi = map(float, np.percentile(sample, [2.5, 97.5])) if len(sample) else (None, None)
    return float(v[0]) if np.isfinite(v[0]) else None, lo, hi, len(sample)


def _alarm(key, cell, reps):
    counts, moves = cell
    n, ref, fixed, own = map(int, counts[:, 0])
    sign = -1 if key["kind"] == "normal" else 1
    for tag, diff in (("", own-ref), ("fixed_", fixed-ref), ("cal_", own-fixed)):
        p.check(moves[tag+"rescued"]-moves[tag+"lost"] == sign*diff, "alarm transition mismatch")
    # Match paired.quality_table's operation order on every replicate.
    r, f, a = (100 * p.divide(v, counts[0]) for v in counts[1:])
    ref_pp, ref_lo, ref_hi, _ = _ci(r)
    own_pp, own_lo, own_hi, _ = _ci(a)
    point, lo, hi, valid = _ci(a-r)
    old, old_lo, old_hi, _ = _ci(f-r)
    return dict(key, n=n, ref_hits=ref, fixed_hits=fixed, own_hits=own,
                ref_pp=ref_pp, ref_lo=ref_lo, ref_hi=ref_hi,
                own_pp=own_pp, own_lo=own_lo, own_hi=own_hi,
                point=point, lo=lo, hi=hi, valid=valid, reps=reps,
                fixed=old, fixed_lo=old_lo, fixed_hi=old_hi,
                cal_pp=point-old if n else None, **moves)


def _raw(out, key, cell, products, reps):
    acc, points = cell
    common = len(points)
    n = sum(v[2] for v in points.values())
    normal = sum(v[3] for v in points.values())
    delta = baseline = point = lo = hi = None
    valid = 0
    if common:
        treated = sum(v[0] for v in points.values())
        reference = sum(v[1] for v in points.values())
        total = treated-reference
        delta, baseline, point = (float(z/common) for z in (treated, reference, total))
        estimate, lo, hi, valid = _ci(acc/common)
        p.check(math.isclose(estimate, point, abs_tol=1e-10, rel_tol=1e-12), "point mismatch")
        for product, (x, y, _, _) in points.items():
            rest = common-1
            value = (total-(x-y))/rest if rest else None
            out["leave_one"].append(dict(key, omitted=product, remaining=rest,
                point=float(value) if rest else None,
                reversed=bool(value*total < 0) if rest else None,
                to_zero=bool(total and value == 0) if rest else None))
    out["raw"].append(dict(key, products=products, common=common, n=n, normal=normal,
                           defect_change=delta, normal_change=baseline, point=point,
                           lo=lo, hi=hi, valid=valid, reps=reps))


def analyze(data, *, seed=42, reps=2000):
    """Return aggregate tables. The inputs are paired scores, never features or layouts."""
    p.check(se._int(seed) and seed >= 0 and se._int(reps) and reps > 0, "invalid seed or reps")
    reps = int(reps)
    try:
        parts, datasets = _index(data)
    except KeyError as error:
        raise ValueError(f"missing input field {error}") from error
    rngs = [np.random.default_rng(z) for z in np.random.SeedSequence(int(seed)).spawn(2)]
    out = {k: [] for k in TABLES}
    for ds, products in datasets.items():
        totals = defaultdict(lambda: (np.zeros((4, reps+1)), Counter()))
        contrasts = defaultdict(lambda: (np.zeros(reps+1), {}))
        for _, name in products:
            _product(out, totals, contrasts, ds, name, parts[ds, name, "A"],
                     parts[ds, name, "calibration"], rngs, reps)
        for a, b in PAIRS:
            for k in KINDS:
                key = dict(dataset=ds, layout=a.split("_")[1], candidate=a, reference=b, kind=k)
                out["alarms"].append(_alarm(key, totals[a, b, k], reps))
                if k != "normal":
                    _raw(out, key, contrasts[a, b, k], len(products), reps)
    return out
