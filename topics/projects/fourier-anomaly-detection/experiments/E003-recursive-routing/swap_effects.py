"""R111 offline mask attribution only. No scoring, deployment or selection interface."""
from __future__ import annotations

from collections import defaultdict
import math
from numbers import Integral, Real

import numpy as np


ARMS = ("R", "M", "F")
LAYOUTS = (("R", "all"), ("M", "all"), ("F", "all"),
           ("R", "exclusive"), ("M", "exclusive"))
KEYS = tuple((arm, scope, donor) for donor in (0, 1) for arm, scope in LAYOUTS)
FAILURES = ("empty_allowed", "no_hit", "insufficient_controls")
COSTS = ("treated_sq", "control_sq", "mismatch_sq", "max_gap")
CONTRASTS = (("ct", "control", "treated"), ("tb", "treated", "base"),
             ("cb", "control", "base"))
SIZES = ("tiny", "other", "all")


def _check(test, why):
    if not test:
        raise ValueError(why)


def _int(x):
    return isinstance(x, Integral) and not isinstance(x, bool)


def _num(x):
    return isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x)


def _swaps(rows, positive):
    _check(isinstance(rows, list) and len(rows) == (10 if positive else 0), "swap scope")
    table = {}
    for r in rows:
        _check(isinstance(r, dict) and _int(r.get("donor")), "invalid donor")
        key = r.get("arm"), r.get("scope"), int(r["donor"])
        _check(key in KEYS and key not in table, "missing or duplicate intervention")
        table[key] = r
        a, h, p = (r.get(k) for k in ("allowed_n", "hit_n", "pool_n"))
        _check(all(_int(x) and 0 <= x <= 576 for x in (a, h, p)) and a == h+p, "pool counts")
        expected = ("empty_allowed" if not a else "no_hit" if not h else
                    "insufficient_controls" if p < h else "ok")
        _check(r.get("status") == expected, "all-hit matching status")
        for k in COSTS:
            v = r.get(k)
            _check((_num(v) and v >= 0) or (expected != "ok" and v is None), "invalid cost")
        for k in ("treated_score", "control_score"):
            _check(k in r and (_num(r[k]) if expected == "ok" else r[k] is None), "swap score")
    if positive:
        for arm, scope in LAYOUTS:
            for k in ("hit_n", "pool_n"):
                x = table[arm, scope, 0][k]
                _check(x == table[arm, scope, 1][k], "donor-dependent mask geometry")
                _check(x <= table[arm, "all", 0][k], "exclusive not a subset")
    return table


def _validate(items):
    _check(isinstance(items, list) and items, "empty input")
    ids, groups, tables = set(), {}, {}
    buckets = defaultdict(lambda: defaultdict(list))
    for r in items:
        _check(isinstance(r, dict) and all(isinstance(r.get(k), str) and r[k]
               for k in ("id", "dataset", "product", "role", "group_id")), "identity")
        sid, role, g = r["id"], r["role"], r["group_id"]
        key = r["dataset"], r["product"]
        _check(sid not in ids and groups.setdefault(g, (key, role)) == (key, role),
               "duplicate or shared group")
        ids.add(sid)
        _check(role in ("A", "calibration") and r.get("branch") in ("L", "H"), "scope")
        y, tiny, base = r.get("label"), r.get("tiny"), r.get("base")
        _check(_int(y) and y in (0, 1) and isinstance(tiny, (bool, np.bool_))
               and (not tiny or y) and (not y or role == "A"), "label")
        _check(isinstance(base, dict) and all(_num(base.get(a)) for a in ARMS), "base score")
        tables[sid] = _swaps(r.get("swap"), y)
        buckets[key][role].append(r)
    for sides in buckets.values():
        _check(set(sides) == {"A", "calibration"}, "unpaired product")
        for rows in sides.values():
            rows.sort(key=lambda x: x["id"])
    return buckets, tables


def _weights(rows, reps, rng):
    """paired.grouped/weights order, with explicit reps and no delete-group rows."""
    groups, strata = defaultdict(list), defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["group_id"]].append(i)
    for g in sorted(groups):
        kinds = {"tiny" if rows[i]["tiny"] else "other" if rows[i]["label"] else "normal"
                 for i in groups[g]}
        strata[tuple(sorted(kinds))].append(g)
    w = np.ones((reps+1, len(rows)), np.int32)
    for key in sorted(strata):
        gs = strata[key]
        n = len(gs)
        if n == 1:
            continue
        indices = rng.integers(n, size=(reps, n)) + n*np.arange(reps)[:, None]
        freq = np.bincount(indices.ravel(), minlength=reps*n).reshape(reps, n)
        for i, g in enumerate(gs):
            w[1:, groups[g]] = freq[:, i, None]
    return w


def _threshold(x, w):
    order = np.argsort(x)
    cumulative = w[:, order].cumsum(axis=1, dtype=np.int32)
    n = cumulative[:, -1]
    rank = n-n//20
    cut = x[order[(cumulative >= rank[:, None]).argmax(axis=1)]]
    _check(n.min() > 0 and cut[0] == np.sort(x)[len(x)-len(x)//20-1], "base threshold")
    return cut


def _weighted(w, values):
    # Values may be constant over draws (scores) or depend on the paired cut.
    if values.ndim == 1:
        return np.einsum("ij,j->i", w, values, dtype=np.float64)
    return np.einsum("ij,ij->i", w, values, dtype=np.float64)


def _add(dst, src):
    for k, v in src.items():
        if k == "max_gap":
            dst[k] = max(dst.get(k, 0.), v)
        elif k not in dst:
            dst[k] = v.copy() if isinstance(v, np.ndarray) else v
        else:
            dst[k] += v


def _point_cost(rows, ok, branch):
    valid = [r for r, good in zip(rows, ok) if good]
    out = {k: sum(r["status"] == k for r in rows) for k in FAILURES}
    out.update({k: sum(int(r[k]) for r in rows) for k in ("allowed_n", "hit_n", "pool_n")})
    out.update(hit_images=sum(int(r["hit_n"] > 0) for r in rows),
               ok_hits=sum(int(r["hit_n"]) for r in valid),
               H_n=int(branch.sum()), H_ok=int((branch & ok).sum()))
    for k in COSTS[:3]:
        out[k] = math.fsum(r[k] for r in valid)
    gaps = [float(r["treated_sq"])-float(r["control_sq"]) for r in valid]
    out.update(max_gap=max((float(r["max_gap"]) for r in valid), default=0.),
               abs_sq_difference=math.fsum(map(abs, gaps)),
               treated_larger=sum(v > 0 for v in gaps), control_larger=sum(v < 0 for v in gaps))
    return out


def _tally(rows, w, branch, original, detected, cuts, arm, scope):
    ok = np.array([r["status"] == "ok" for r in rows], bool)
    scores = {"base": original[arm]}
    calls = {"base": detected[arm]}
    for side in ("control", "treated"):
        scores[side] = np.array([r[side+"_score"] if good else 0.
                                 for r, good in zip(rows, ok)], np.float64)
        calls[side] = scores[side] > cuts[arm][:, None]
    matched = w*ok
    totals = dict(n=w.sum(axis=1), ok=matched.sum(axis=1))
    point = _point_cost(rows, ok, branch)
    for name, alert in calls.items():
        point[name+"_tp"] = int((alert[0] & ok).sum())
    for tag, x, y in CONTRASTS:
        delta = scores[x]-scores[y]
        totals[tag+"_score"] = _weighted(matched, delta)
        totals[tag+"_alarm"] = _weighted(matched, calls[x].astype(np.int8)-calls[y])
        point[tag+"_rescue"] = int((ok & calls[x][0] & ~calls[y][0]).sum())
        point[tag+"_loss"] = int((ok & ~calls[x][0] & calls[y][0]).sum())
        point[tag+"_up"] = int((ok & (delta > 0)).sum())
        point[tag+"_down"] = int((ok & (delta < 0)).sum())
        _check(point[tag+"_rescue"]-point[tag+"_loss"] == totals[tag+"_alarm"][0],
               "alarm attribution mismatch")
    exclusive = {}
    if scope == "exclusive":
        # Membership itself changes on each independent calibration resample.
        other = "M" if arm == "R" else "R"
        only = w * (calls["base"] & ~detected[other])
        valid = only*ok
        c, t = calls["control"], calls["treated"]
        eligible = np.array([r["hit_n"] > 0 for r in rows], bool)
        exclusive = dict(n=only.sum(axis=1), hit=_weighted(only, eligible),
                         ok=valid.sum(axis=1), control_only=_weighted(valid, c & ~t),
                         treated_only=_weighted(valid, ~c & t), both=_weighted(valid, c & t),
                         neither=_weighted(valid, ~c & ~t))
        _check(np.array_equal(sum(exclusive[k] for k in ("control_only", "treated_only",
               "both", "neither")), exclusive["ok"]), "exclusive transition mismatch")
    return point, totals, exclusive


def _actual(dataset, product, arm, cal, cut, detected, pos, tiny):
    return dict(dataset=dataset, product=product, arm=arm, cut=float(cut),
                cal_n=len(cal), cal_fp=int((cal > cut).sum()), cal_ties=int((cal == cut).sum()),
                n=len(pos), normal=int((~pos).sum()), positive=int(pos.sum()), tiny=int(tiny.sum()),
                fp=int((detected & ~pos).sum()), tp=int((detected & pos).sum()),
                tiny_tp=int((detected & tiny).sum()))


def _balance(rows, key, alert, cuts):
    """Sign of residual energy imbalance before consulting either swap response."""
    arm, scope, _ = key
    matched = [(i, r) for i, r in enumerate(rows) if r["status"] == "ok"]
    for cohort in (("matched", "winner") if scope == "exclusive" else ("matched",)):
        other = "M" if arm == "R" else "R"
        subset = [r for i, r in matched if cohort == "matched" or
                  (alert[arm][0, i] and not alert[other][0, i])]
        for sign, label in ((-1, "control_larger"), (0, "equal"), (1, "treated_larger")):
            group = [r for r in subset if np.sign(r["treated_sq"]-r["control_sq"]) == sign]
            t = [r["treated_score"] > cuts[arm][0] for r in group]
            c = [r["control_score"] > cuts[arm][0] for r in group]
            yield (cohort, label), dict(ok=len(group),
                hit_n=sum(r["hit_n"] for r in group),
                treated_sq=math.fsum(r["treated_sq"] for r in group),
                control_sq=math.fsum(r["control_sq"] for r in group),
                mismatch_sq=math.fsum(r["mismatch_sq"] for r in group),
                control_only=sum(int(x and not y) for x, y in zip(c, t)),
                treated_only=sum(int(y and not x) for x, y in zip(c, t)),
                ct_sum=math.fsum(r["control_score"]-r["treated_score"] for r in group))


def _product(result, ds, name, sides, tables, reps, rng_a, rng_c, accum, omitted, balance):
    a, c = sides["A"], sides["calibration"]
    wa, wc = _weights(a, reps, rng_a), _weights(c, reps, rng_c)
    pos = np.array([r["label"] for r in a], bool)
    tiny = np.array([r["tiny"] for r in a], bool)
    high = np.array([r["branch"] == "H" for r in a], bool)
    base, calls, cuts = {}, {}, {}
    for arm in ARMS:
        cal = np.array([r["base"][arm] for r in c], np.float64)
        base[arm] = np.array([r["base"][arm] for r in a], np.float64)
        cut = cuts[arm] = _threshold(cal, wc)
        calls[arm] = base[arm] > cut[:, None]
        result["actual"].append(_actual(ds, name, arm, cal, cut[0], calls[arm][0], pos, tiny))
    for size, mask in zip(SIZES, (tiny, pos & ~tiny, pos)):
        ix = np.flatnonzero(mask)
        score = {arm: v[ix] for arm, v in base.items()}
        alert = {arm: v[:, ix] for arm, v in calls.items()}
        weight = wa[:, ix]
        for key in KEYS:
            arm, scope, donor = key
            rows = [tables[a[i]["id"]][key] for i in ix]
            point, totals, exclusive = _tally(rows, weight, high[ix], score, alert, cuts, arm, scope)
            k = arm, scope, donor, size
            for target, value in zip(accum[k], (point, totals, exclusive)):
                _add(target, value)
            omitted[k][name] = {f: float(v[0]) for f, v in totals.items()}
            for subgroup, info in _balance(rows, key, alert, cuts):
                _add(balance[k][subgroup], info)


def _mean(numerator, denominator, scale):
    return float(numerator)*scale/float(denominator) if denominator else None


def _interval(num, den, scale):
    valid = den[1:] > 0
    samples = num[1:][valid]*scale/den[1:][valid]
    lo, hi = map(float, np.percentile(samples, [2.5, 97.5])) if len(samples) else (None, None)
    return dict(point=_mean(num[0], den[0], scale), lo=lo, hi=hi, valid=len(samples))


def _exclusive(meta, x):
    out = dict(**meta, direction=meta["arm"]+"_only", **{k: int(v[0]) for k, v in x.items()})
    _check(out["n"] >= out["hit"] >= out["ok"], "invalid exclusive upper bound")
    nums = dict(control_only=x["control_only"], treated_only=x["treated_only"],
                net=x["control_only"]-x["treated_only"])
    for contrast, num in nums.items():
        for den in ("n", "ok"):
            prefix = contrast+"_"+den+"_pp"
            for field, value in _interval(num, x[den], 100).items():
                out[prefix+("" if field == "point" else "_"+field)] = value
    return out


def _report(result, ds, accum, omitted, reps, balance):
    for k, (point, totals, exclusive) in accum.items():
        arm, scope, donor, size = k
        meta = dict(dataset=ds, arm=arm, scope=scope, donor=donor, size=size)
        n, ok = (int(totals[v][0]) for v in ("n", "ok"))
        _check(n == ok + sum(point[f] for f in FAILURES), "status balance")
        effect = dict(**meta, n=n, ok=ok, **point)
        effect.update(L_n=n-point["H_n"], L_ok=ok-point["H_ok"],
                      treated_minus_control_sq=point["treated_sq"]-point["control_sq"],
                      rms_gap=math.sqrt(point["mismatch_sq"]/point["ok_hits"]) if ok else None)
        if not ok:
            for field in (*COSTS, "abs_sq_difference", "treated_minus_control_sq"):
                effect[field] = None
        drops = {prod: dict(**meta, omitted=prod, n=n-int(rec["n"]), ok=ok-int(rec["ok"]))
                 for prod, rec in omitted[k].items()}
        for tag, _, _ in CONTRASTS:
            for quantity, scale in (("score", 1.), ("alarm", 100.)):
                key = tag+"_"+quantity
                values = totals[key]
                effect[key+"_sum"] = float(values[0]) if quantity == "score" else int(values[0])
                for den in ("ok", "n"):
                    name = key+"_"+den+("_pp" if scale == 100 else "")
                    dist = _interval(values, totals[den], scale)
                    effect[name] = dist["point"]
                    result["intervals"].append(dict(**meta, measure=name, denominator=effect[den],
                                                    reps=reps, **dist))
                for prod, drop in drops.items():
                    # Sum retained products directly. Subtracting two nearly
                    # equal FP64 totals can leave a spurious signed residue.
                    retained = math.fsum(v[key] for p, v in omitted[k].items() if p != prod)
                    for den in ("ok", "n"):
                        name = key+"_"+den+("_pp" if scale == 100 else "")
                        drop[name] = _mean(retained, drop[den], scale)
                    full = effect[key+"_sum"]
                    drop[key+"_reversed"] = (int(retained < 0 < full or full < 0 < retained)
                                               if drop["ok"] else None)
        result["leave_one"].extend(drops.values())
        result["effects"].append(effect)
        if exclusive:
            result["exclusive"].append(_exclusive(meta, exclusive))
        for (cohort, energy), b in balance[k].items():
            net = b["control_only"]-b["treated_only"]
            result["balance"].append(dict(**meta, cohort=cohort, energy=energy, **b,
                ct_score=_mean(b["ct_sum"], b["ok"], 1.), ct_net=net,
                ct_alarm_pp=_mean(net, b["ok"], 100.)))
        for cohort in ("matched", "winner") if exclusive else ("matched",):
            bins = [b for (pop, _), b in balance[k].items() if pop == cohort]
            targets = ((ok, point["ct_rescue"], point["ct_loss"]) if cohort == "matched" else
                       tuple(int(exclusive[t][0]) for t in ("ok", "control_only", "treated_only")))
            _check(tuple(sum(b[t] for b in bins) for t in ("ok", "control_only", "treated_only"))
                   == targets, "energy imbalance partition")


def evaluate(items, *, seed=42, reps=2000):
    """Return six JSON-friendly aggregate tables. No swap score enters calibration."""
    _check(_int(seed) and seed >= 0 and _int(reps) and reps > 0, "invalid seed or reps")
    reps = int(reps)
    buckets, tables = _validate(items)
    rng_a, rng_c = (np.random.default_rng(s) for s in np.random.SeedSequence(int(seed)).spawn(2))
    result = {k: [] for k in ("actual", "effects", "intervals", "leave_one", "exclusive", "balance")}
    for ds in sorted({d for d, _ in buckets}):
        accum = defaultdict(lambda: ({}, {}, {}))
        omitted = defaultdict(dict)
        balance = defaultdict(lambda: defaultdict(dict))
        for _, name in sorted(pair for pair in buckets if pair[0] == ds):
            _check(name != "*", "reserved product name")
            _product(result, ds, name, buckets[ds, name], tables, reps, rng_a, rng_c, accum, omitted, balance)
        for arm in ARMS:
            rows = [v for v in result["actual"] if v["dataset"] == ds and v["arm"] == arm]
            result["actual"].append(dict(dataset=ds, product="*", arm=arm, cut=None,
                **{k: sum(r[k] for r in rows) for k in rows[0]
                   if k not in ("dataset", "product", "arm", "cut")}))
        _report(result, ds, accum, omitted, reps, balance)
    return result
