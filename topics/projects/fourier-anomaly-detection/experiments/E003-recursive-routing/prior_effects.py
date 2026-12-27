"""D128. Paired development diagnostics for one fixed binary gate and five stored readouts."""
from __future__ import annotations

from fractions import Fraction
import math
from numbers import Real

import numpy as np

import paired as p
from paired import check


AG, R69 = "ag_random_16", "r69_mad"
BASE = (AG, R69, "uniform", "merger-only", "P61-160510")
ADDITIVE = {"ag_prior": (AG, 1.), "uniform_prior": ("uniform", 1.),
            "ag_reverse": (AG, -1.), "ag_half": (AG, .5)}
LEX = "ag_hfirst"
NEW = (*ADDITIVE, LEX)
ARMS = (*BASE, *NEW)
PAIRS = tuple((a, b) for a in NEW for b in BASE) + tuple((NEW[0], a) for a in NEW[1:]) + ((R69, AG),)
METRICS = tuple(p.LIMIT)
TABLES = ("quality", "pairs", "products", "leave_product", "fits")
INDEX = {arm: i for i, arm in enumerate(ARMS)}
FIXED = {a: len(ARMS)+j for j, a in enumerate(ADDITIVE)}


def _groups(items):
    seen, owners = set(), {}
    for r in items:
        p.identifiers(r)
        role, i = r["role"], r["id"]
        check(i not in seen and role in ("A", "calibration") and (role == "A" or not r["label"]),
              "duplicate ID or invalid role")
        seen.add(i)
        scope = (*p.product(r), role)
        check(owners.setdefault(r["group_id"], scope) == scope, "group crosses product or role")
        check(r["branch"] in ("L", "H") and r["dataset"] != "equal", "bad branch or dataset")
        for a in BASE:
            x = r.get(a)
            check(isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x), "bad raw score")
    parts = p.bucket(sorted(items, key=lambda r: r["id"]), lambda r: (*p.product(r), r["role"]))
    keys = sorted({(d, name) for d, name, _ in parts})
    check(keys and len(parts) == 2*len(keys), "missing calibration or A")
    return parts, p.bucket(keys, lambda key: key[0])


def delta(nl, nh):
    return math.log((int(nl)+0.5)/(int(nh)+0.5))


def _keys(x, high, shifts):
    """Raw values followed by the distinct offsets, lifted to a common binary unit."""
    numbers = [float(z).as_integer_ratio() for z in np.r_[x, shifts]]
    unit = max(q for _, q in numbers)
    ticks = [n*(unit//q) for n, q in numbers]
    size = len(x)
    bound = max(map(abs, ticks[:size])) + max(map(abs, ticks[size:]))
    value = np.array(ticks, dtype=np.int64 if bound <= np.iinfo(np.int64).max else object)
    raw, offset = value[:size], value[size:]
    return raw[None, :] + offset[:, None]*high, raw, unit


def _locations(order, wc):
    """Index in calibration of the first weighted observation reaching ceil(.95 n)."""
    total = np.take_along_axis(wc, order, 1).cumsum(1)
    n = total[:, -1:]
    check((n > 0).all(), "empty calibration")
    j = (total >= n-n//20).argmax(1)
    return order[np.arange(len(wc)), j]


def _cut(cut, equal, above, *, exact=None, branch=None, raw=None):
    return dict(cut=cut, cut_hex=cut.hex() if cut is not None else None,
                cut_exact=str(exact) if exact is not None else None, cut_branch=branch,
                cut_raw=raw, cut_raw_hex=raw.hex() if raw is not None else None,
                cal_equal=int(equal), cal_over=int(above))


def _additive(x, high, wc, shifts, original_cut):
    """Calibration first. Reuse identical offsets but recompute weighted cuts in every draw."""
    size = wc.shape[1]
    offsets, inverse = np.unique(shifts, return_inverse=True)
    scores, raw, unit = _keys(x, high, offsets)
    sorted_cal = scores[:, :size].argsort(axis=1)
    orig = x[:size].argsort()
    indices = orig[np.searchsorted(x[:size], original_cut, sorter=orig)]
    check(np.array_equal(x[indices], original_cut), "base cutoff missing")
    calls = np.empty((len(wc), len(x)-size), bool)
    fixed = np.empty_like(calls)
    for start in range(0, len(wc), 128):
        b = slice(start, start+128)
        owner = inverse[b]
        ids = _locations(sorted_cal[owner], wc[b])
        cut = scores[owner, ids]
        query = scores[owner, size:]
        calls[b] = query > cut[:, None]
        fixed[b] = query > raw[indices[b], None]
        if start == 0:
            value = Fraction(int(cut[0]), unit)
            cal = scores[owner[0], :size]
            info = _cut(float(value), (cal == cut[0]).sum(), (cal > cut[0]).sum(), exact=value)
    check(np.array_equal(fixed[:, ~high[size:]], x[None, size:][:, ~high[size:]] > original_cut[:, None]),
          "fixed parent changed on L")
    return calls, fixed, info


def _lex(x, high, wc):
    size = wc.shape[1]
    order = np.lexsort((x[:size], high[:size]))
    selected = _locations(np.broadcast_to(order, wc.shape), wc)
    q, gate = x[selected, None], high[selected, None]
    calls = (high[size:] > gate) | ((high[size:] == gate) & (x[size:] > q))
    same = high[:size] == gate[0, 0]
    ties = same & (x[:size] == q[0, 0])
    above = (high[:size] > gate[0, 0]) | (same & (x[:size] > q[0, 0]))
    return calls, _cut(None, ties.sum(), above.sum(), branch="H" if gate[0, 0] else "L", raw=float(q[0, 0]))


def _interval(prefix, values):
    return {prefix+k: v for k, v in p.interval(values).items()}


def _quality(head, num, den, cuts=None):
    rates = 100*p.divide(num, den[:, None, :])
    for j, a in enumerate(ARMS):
        row = dict(**head, arm=a, normal=int(den[0, 2]), positive=int(den[0, 1]), tiny=int(den[0, 0]),
                   fp=int(num[0, j, 2]), tp=int(num[0, j, 1]), tiny_tp=int(num[0, j, 0]))
        if cuts is not None:
            row.update(cuts[a])
        for k, m in enumerate(METRICS):
            row.update(_interval(m+"_", rates[:, j, k]))
        yield row


def _product(head, q, cal, rng, rng_cal, out):
    w = p.weights(q, rng)[0][:p.BASE]
    wc = p.weights(cal, rng_cal)[0][:p.BASE]
    n = len(cal)
    high = np.array([r["branch"] == "H" for r in cal+q])
    nh = wc[:, high[:n]].sum(1)
    nl = wc.sum(1)-nh
    offset = np.array([delta(a, b) for a, b in zip(nl, nh)])
    out["fits"].append(dict(**head, n=n, nh=int(nh[0]), nl=int(nl[0]),
        groups=len({r["group_id"] for r in cal}),
        groups_h=len({r["group_id"] for r in cal if r["branch"] == "H"}),
        groups_l=len({r["group_id"] for r in cal if r["branch"] == "L"}),
        empty_h=int((nh[1:] == 0).sum()), empty_l=int((nl[1:] == 0).sum()),
        delta=float(offset[0]), delta_hex=float(offset[0]).hex(),
        **{k:v for k,v in _interval("delta_", offset).items() if k != "delta_point"}))
    y = np.array([r["label"] for r in q], bool)
    masks = np.column_stack(([r["tiny"] for r in q], y, ~y))
    by_label = masks.astype(np.int64)
    den = w @ by_label
    num = np.empty((len(w), len(ARMS)+len(FIXED), 3), np.int64)
    observed = np.empty((len(q), num.shape[1]), bool)
    def count(j, calls):
        num[:, j] = (w*calls) @ by_label
        observed[:, j] = calls[0]
    info, original = {}, {}
    scores = {a:np.array([r[a] for r in cal+q], float) for a in BASE}
    for arm, x in scores.items():
        cut = original[arm] = p.thresholds(x[:n], wc)
        info[arm] = _cut(float(cut[0]), (x[:n] == cut[0]).sum(), (x[:n] > cut[0]).sum())
        count(INDEX[arm], x[n:] > cut[:, None])
    for arm, (base, factor) in ADDITIVE.items():
        calls, fixed, info[arm] = _additive(scores[base], high, wc, factor*offset, original[base])
        count(INDEX[arm], calls)
        count(FIXED[arm], fixed)
    calls, info[LEX] = _lex(scores[AG], high, wc)
    count(INDEX[LEX], calls)
    for item in info.values():
        check(item["cal_over"] <= n//20 < item["cal_over"]+item["cal_equal"], "threshold rank")
    out["products"].extend(_quality(head, num, den, info))
    return dict(name=head["product"], num=num, den=den, masks=masks, observed=observed, high=high[n:],
                groups=np.array([r["group_id"] for r in q]))


def _moves(point, a, b, k):
    keys = ("n", "rescued", "lost", "both_correct", "both_wrong", "changed_groups",
            "n_L", "rescued_L", "lost_L", "n_H", "rescued_H", "lost_H")
    if point is None:
        return dict.fromkeys(keys)
    mask = point["masks"][:, k]
    calls = point["observed"][mask]
    h = point["high"][mask]
    ca, cb = (calls[:, j] == (METRICS[k] != "fpr") for j in (a, b))
    up, down = ca & ~cb, cb & ~ca
    out = dict(n=len(calls), rescued=int(up.sum()), lost=int(down.sum()),
               both_correct=int((ca & cb).sum()), both_wrong=int((~ca & ~cb).sum()),
               changed_groups=len(set(point["groups"][mask][ca != cb])))
    for side, sub in (("L", ~h), ("H", h)):
        out.update({"n_"+side: int(sub.sum()), "rescued_"+side: int((sub & up).sum()),
                    "lost_"+side: int((sub & down).sum())})
    return out


def _compare(ds, rates, point):
    for candidate, reference in PAIRS:
        a, b = INDEX[candidate], INDEX[reference]
        fixed = FIXED[candidate] if candidate in ADDITIVE and reference == ADDITIVE[candidate][0] else None
        for k, metric in enumerate(METRICS):
            row = dict(dataset=ds, candidate=candidate, reference=reference, metric=metric,
                       **p.interval(rates[:, a, k]-rates[:, b, k]), **_moves(point, a, b, k))
            if fixed is not None:
                fc = {**p.interval(rates[:, fixed, k]-rates[:, b, k]), **_moves(point, fixed, b, k)}
                if point is not None:
                    check(fc["rescued_L"] == fc["lost_L"] == 0, "L changed at fixed threshold")
            else:
                fc = dict.fromkeys(("point", "lo", "hi", "valid", *_moves(None, a, b, k)))
            row.update({"fixed_"+key: val for key, val in fc.items()})
            yield row


def _omissions(ds, parts, num, den):
    full = 100*p.divide(num[0], den[0])
    for part in parts:
        left, n = num[0]-part["num"][0], den[0]-part["den"][0]
        remaining = 100*p.divide(left, n)
        for candidate, reference in PAIRS:
            a, b = INDEX[candidate], INDEX[reference]
            for k, metric in enumerate(METRICS):
                original = int(num[0, a, k]-num[0, b, k])
                diff = int(left[a, k]-left[b, k])
                yield dict(dataset=ds, removed=part["name"], candidate=candidate, reference=reference,
                           metric=metric, n=int(n[k]),
                           original=float(full[a, k]-full[b, k]) if den[0, k] else None,
                           point=float(remaining[a, k]-remaining[b, k]) if n[k] else None,
                           reversal=original*diff < 0 if n[k] else None,
                           to_zero=bool(original and diff == 0) if n[k] else None)


def evaluate(items, *, stop=lambda: None):
    """D128 development-only statistics. Inputs are already authenticated by the caller."""
    parts, datasets = _groups(list(items))
    check(1 <= len(datasets) <= 2 and (p.SEED, p.REPS) == (42, 2000), "wrong design")
    rng, rng_cal = map(np.random.default_rng, np.random.SeedSequence(p.SEED).spawn(2))
    out = {k: [] for k in TABLES}
    rates = []
    for ds, keys in datasets.items():
        group = []
        for _, name in keys:
            stop()
            group.append(_product(dict(dataset=ds, product=name), parts[ds, name, "A"],
                                  parts[ds, name, "calibration"], rng, rng_cal, out))
        num = sum(u["num"] for u in group)
        den = sum(u["den"] for u in group)
        point = {key: np.concatenate([u[key] for u in group])
                 for key in ("observed", "masks", "high", "groups")}
        check(np.array_equal(num[0], point["observed"].astype(np.int64).T @ point["masks"]),
              "inconsistent calls and counts")
        out["quality"].extend(_quality(dict(dataset=ds), num, den))
        v = 100*p.divide(num, den[:, None, :])
        out["pairs"].extend(_compare(ds, v, point))
        out["leave_product"].extend(_omissions(ds, group, num, den))
        rates.append(v)
    if len(rates) == 2:
        out["pairs"].extend(_compare("equal", (rates[0]+rates[1])/2, None))
    return out
