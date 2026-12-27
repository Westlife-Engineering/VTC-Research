"""D114j. Paired propagation contrasts on frozen layouts. Offline attribution only."""
from collections import defaultdict
import math

import numpy as np

import swap_effects as se


TABLES = ("actual", "effects", "leave_one", "groups")
ARMS = ("R", "M", "F")
PARTS = ("local", "far", "both", "common")
# The common complement is a separate contrast, outside the original decomposition.
COMPONENTS = (*PARTS[:3], "local_share", "far_share", "interaction", "common")
SCORE = slice(2, 2+len(PARTS))
ALARM = slice(SCORE.stop, SCORE.stop+len(PARTS))
SHIFT_SCORE = slice(ALARM.stop, ALARM.stop+2)           # control, treated vs base
SHIFT_ALARM = slice(SHIFT_SCORE.stop, SHIFT_SCORE.stop+2)
WIDTH = SHIFT_ALARM.stop
FAMILIES = (("no_hit", "partial_hit", "full_hit"),
            ("R_only", "M_only", "both_alarm", "neither_alarm"),
            ("treated_larger", "control_larger", "equal"), ("L", "H"))
SIDES = ("control_scores", "treated_scores")
_check = se._check


def _validate_swaps(r):
    applicable = r["role"] == "A" and r["tiny"]
    swaps = r.get("swaps")
    _check(isinstance(swaps, list) and len(swaps) == (2 if applicable else 0), "swap scope")
    by_donor = {}
    for s in swaps:
        _check(isinstance(s, dict) and se._int(s.get("donor")), "bad donor")
        d = int(s["donor"])
        _check(d in (0, 1) and d not in by_donor, "duplicate or unknown donor")
        by_donor[d] = s
        h = s.get("hits")
        _check(isinstance(h, dict) and h.keys() == set(ARMS) and all(map(se._int, h.values())),
               "layout counts")
        _check(1 <= h["F"] <= 576 and all(0 <= h[a] <= 192 and 0 <= h["F"]-h[a] <= 384
                                           for a in ("R", "M")), "impossible hit count")
        _check(s.get("status") in ("ok", "insufficient_controls"), "matching status")
        ok = s["status"] == "ok"
        for k in se.COSTS:
            needed = ok or k == "treated_sq"
            _check(k in s and ((se._num(s[k]) and s[k] >= 0) if needed else s[k] is None),
                   "invalid matching cost")
        # Every stratum must have at least as many controls as targets. Only
        # necessary marginal bounds can be checked without the actual layouts.
        if ok:
            _check(all(h[a] <= 96 and h["F"]-h[a] <= 192 for a in ("R", "M")),
                   "infeasible matching counts")
        for side in SIDES:
            scores = s.get(side)
            _check(isinstance(scores, dict) and scores.keys() == (set(ARMS) if ok else set()),
                   "swap score scope")
            for a, z in scores.items():
                _check(isinstance(z, dict) and z.keys() == set(PARTS) and all(map(se._num, z.values())),
                       "incomplete or invalid swap score")
                if h[a] == 0:
                    _check(z["local"] == r["base"][a] and z["both"] == z["far"] == z["common"],
                           "no-hit identity violated")
                if 2*h[a] == (576 if a == "F" else 192):
                    _check(z["common"] == r["base"][a], "empty common complement changed")
    if applicable:
        _check(all(by_donor[0][k] == by_donor[1][k] for k in ("hits", "status")),
               "donor-dependent eligibility or geometry")
    return by_donor


def _index(data):
    _check(isinstance(data, list) and data, "empty input")
    buckets = defaultdict(lambda: defaultdict(list))
    swaps, owners = {}, {}
    for r in data:
        _check(isinstance(r, dict) and all(isinstance(r.get(k), str) and r[k]
               for k in ("id", "dataset", "product", "role", "group_id")), "invalid identity")
        key, sid, role = (r["dataset"], r["product"]), r["id"], r["role"]
        _check(key[1] != "*" and role in ("A", "calibration") and r.get("branch") in ("L", "H"),
               "wrong scope")
        _check(sid not in swaps and owners.setdefault(r["group_id"], (key, role)) == (key, role),
               "duplicate ID or shared group")
        y, tiny = r.get("label"), r.get("tiny")
        _check(se._int(y) and y in (0, 1) and isinstance(tiny, (bool, np.bool_))
               and (not tiny or y) and (role == "A" or not y), "label")
        _check(isinstance(r.get("base"), dict) and all(se._num(r["base"].get(a)) for a in ARMS),
               "bad original score")
        swaps[sid] = _validate_swaps(r)
        buckets[key][role].append(r)
    for sides in buckets.values():
        _check(set(sides) == {"A", "calibration"}, "unpaired product")
        for rows in sides.values():
            rows.sort(key=lambda r: r["id"])
    return buckets, swaps


def _product(result, ds, product, sides, swaps, reps, rng_a, rng_c, totals, records):
    a, c = sides["A"], sides["calibration"]
    # Consume both streams for every product, including those without tiny defects.
    wa, wc = se._weights(a, reps, rng_a), se._weights(c, reps, rng_c)
    pos = np.array([r["label"] for r in a], bool)
    tiny = np.array([r["tiny"] for r in a], bool)
    cuts = {}
    for arm in ARMS:
        cal = np.array([r["base"][arm] for r in c], np.float64)
        cut = cuts[arm] = se._threshold(cal, wc)
        alarm = np.array([r["base"][arm] for r in a], np.float64) > cut[0]
        result["actual"].append(se._actual(ds, product, arm, cal, cut[0], alarm, pos, tiny))

    rows = [a[i] for i in np.flatnonzero(tiny)]
    wt = wa[:, tiny]
    point = {a: float(cut[0]) for a, cut in cuts.items()}
    for donor in (0, 1):
        items = [swaps[r["id"]][donor] for r in rows]
        records[donor].extend((r, s, point) for r, s in zip(rows, items, strict=True))
        ok = np.array([s["status"] == "ok" for s in items], bool)
        matched = [s for s in items if s["status"] == "ok"]
        w = wt[:, ok]
        for arm in ARMS:
            # n, ok, matched score and alarm differences, then common vs original
            # on exactly the same images. Column zero is the original sample.
            z = np.zeros((WIDTH, reps+1), np.float64)
            z[0], z[1] = wt.sum(1), w.sum(1)
            cut = cuts[arm][:, None]
            base = np.array([r["base"][arm] for r in rows], np.float64)[ok]
            for j, part in enumerate(PARTS):
                control, treated = (np.array([s[k][arm][part] for s in matched], np.float64)
                                    for k in SIDES)
                z[SCORE.start+j] = se._weighted(w, control-treated)
                z[ALARM.start+j] = se._weighted(w, (control > cut).astype(np.int8) - (treated > cut))
                if part == "common":
                    for i, side in enumerate((control, treated)):
                        z[SHIFT_SCORE.start+i] = se._weighted(w, side-base)
                        z[SHIFT_ALARM.start+i] = se._weighted(w, (side > cut).astype(np.int8) - (base > cut))
                    _check(np.allclose(z[SCORE.start+j], z[SHIFT_SCORE][0]-z[SHIFT_SCORE][1],
                                       rtol=1e-12, atol=1e-10), "common score reconstruction")
                    _check(np.array_equal(z[ALARM.start+j], z[SHIFT_ALARM][0]-z[SHIFT_ALARM][1]),
                           "common alarm reconstruction")
            cell = totals[donor, arm]
            cell["sum"] += z
            cell["points"][product] = z[:, 0].copy()


def _parts(values):
    local, far, both, common = values
    left = (local + both - far) / 2
    right = (far + both - local) / 2
    _check(np.allclose(left+right, both, rtol=1e-12, atol=1e-10), "share reconstruction")
    return (local, far, both, left, right, both-local-far, common)


def _reversed(x, y):
    return int(x < 0 < y or y < 0 < x)


def _changes(z, component):
    """Additional common-only diagnostics on the two sides, relative to the matched originals."""
    result = {}
    for i, side in enumerate(("control", "treated")):
        for key, values, scale in (("shift", z[SHIFT_SCORE][i], 1.),
                                   ("alarm_shift_pp", z[SHIFT_ALARM][i], 100.)):
            name = side+"_"+key
            if z.ndim == 1:  # leave-product point
                result[name] = se._mean(values, z[1], scale) if component == "common" else None
            else:
                ci = se._interval(values, z[1], scale) if component == "common" else {}
                result[name] = ci.get("point")
                for edge in ("lo", "hi"):
                    result[name+"_"+edge] = ci.get(edge)
    return result


def _summaries(out, meta, cell, reps):
    z = cell["sum"]
    keep = {}
    for product in cell["points"]:
        # Do not subtract almost equal totals when checking changes of sign.
        v = np.array([math.fsum(u[j] for p, u in cell["points"].items() if p != product)
                      for j in range(WIDTH)])
        keep[product] = (v, _parts(v[SCORE]), _parts(v[ALARM]))
    n, ok = int(z[0, 0]), int(z[1, 0])
    for j, (component, score, alarm) in enumerate(zip(COMPONENTS, _parts(z[SCORE]), _parts(z[ALARM]), strict=True)):
        key = dict(meta, component=component)
        row = dict(key, n=n, ok=ok, insufficient_controls=n-ok, reps=reps,
                   score_sum=float(score[0]), alarm_net=float(alarm[0]))
        for suffix, den in (("", z[1]), ("_n", z[0])):
            score_ci = se._interval(score, den, 1.)
            alarm_ci = se._interval(alarm, den, 100.)
            row["score"+suffix] = score_ci["point"]
            row["alarm"+suffix+"_pp"] = alarm_ci["point"]
            for edge in ("lo", "hi"):
                row["score"+suffix+"_"+edge] = score_ci[edge]
                row["alarm"+suffix+"_"+edge] = alarm_ci[edge]
            row["valid"+suffix] = score_ci["valid"]
        row.update(_changes(z, component))
        out["effects"].append(row)
        for product, (v, raw, calls) in keep.items():
            count, valid = int(v[0]), int(v[1])
            a, b = raw[j], calls[j]
            out["leave_one"].append(dict(key, omitted=product, n=count, ok=valid,
                score=se._mean(a, valid, 1.), alarm_pp=se._mean(b, valid, 100.),
                score_reversed=_reversed(score[0], a) if valid else None,
                alarm_reversed=_reversed(alarm[0], b) if valid else None, **_changes(v, component)))


def _subsets(records, arm):
    subsets = {"all": records, **{label: [] for family in FAMILIES for label in family}}
    for entry in records:
        r, s, cut = entry
        h = s["hits"]
        subsets["no_hit" if not h[arm] else "full_hit" if h[arm] == h["F"] else "partial_hit"].append(entry)
        ar, am = (r["base"][a] > cut[a] for a in ("R", "M"))
        subsets[("neither_alarm", "R_only", "M_only", "both_alarm")[int(ar)+2*int(am)]].append(entry)
        subsets[r["branch"]].append(entry)
        if s["status"] == "ok":
            t, c = s["treated_sq"], s["control_sq"]
            subsets["treated_larger" if t > c else "control_larger" if c > t else "equal"].append(entry)
    return subsets


def _group(meta, name, records):
    arm, part = meta["arm"], meta["component"]
    matched = [(r, s, cut) for r, s, cut in records if s["status"] == "ok"]
    n, ok = len(records), len(matched)
    base = np.array([r["base"][arm] for r, _, _ in matched], np.float64)
    cut = np.array([v[arm] for _, _, v in matched], np.float64)
    c, t = (np.array([s[k][arm][part] for _, s, _ in matched], np.float64) for k in SIDES)
    b0, bc, bt = base > cut, c > cut, t > cut
    diff = c-t
    up, down = int((bc & ~bt).sum()), int((bt & ~bc).sum())
    costs = {k: math.fsum(s[k] for _, s, _ in matched) if ok else None for k in se.COSTS[:3]}
    targets = sum(int(s["hits"]["F"]) for _, s, _ in matched)
    return dict(meta, group=name, n=n, ok=ok, insufficient_controls=n-ok,
        hit_n=sum(int(s["hits"][arm]) for _, s, _ in matched), target_n=targets,
        no_hit_checked=sum(int(s["hits"][arm] == 0) for _, s, _ in matched),
        **costs, max_gap=max((float(s["max_gap"]) for _, s, _ in matched), default=None),
        rms_gap=math.sqrt(costs["mismatch_sq"]/targets) if ok else None,
        base_tp_all=sum(int(r["base"][arm] > v[arm]) for r, _, v in records),
        base_tp=int(b0.sum()), control_tp=int(bc.sum()), treated_tp=int(bt.sum()),
        control_gain=int((bc & ~b0).sum()), control_loss=int((~bc & b0).sum()),
        treated_gain=int((bt & ~b0).sum()), treated_loss=int((~bt & b0).sum()),
        control_only=up, treated_only=down, alarm_net=up-down, alarm_pp=se._mean(up-down, ok, 100.),
        control_shift=se._mean(math.fsum(c-base), ok, 1.), treated_shift=se._mean(math.fsum(t-base), ok, 1.),
        control_alarm_shift_pp=se._mean(int(bc.sum())-int(b0.sum()), ok, 100.),
        treated_alarm_shift_pp=se._mean(int(bt.sum())-int(b0.sum()), ok, 100.),
        score_up=int((diff > 0).sum()), score_down=int((diff < 0).sum()),
        score_sum=math.fsum(diff), score=se._mean(math.fsum(diff), ok, 1.))


def _groups(out, meta, records, totals):
    subsets = _subsets(records, meta["arm"])
    for j, part in enumerate(PARTS):
        key = dict(meta, component=part)
        rows = {label: _group(key, label, values) for label, values in subsets.items()}
        all_ = rows["all"]
        _check(all_["ok"] == totals[1, 0] and all_["alarm_net"] == totals[ALARM.start+j, 0]
               and math.isclose(all_["score_sum"], totals[SCORE.start+j, 0], rel_tol=1e-12, abs_tol=1e-10),
               "original sample mismatch")
        if part == "common" and all_["ok"]:
            for k, v in _changes(totals[:, 0], part).items():
                _check(math.isclose(v, all_[k], rel_tol=1e-12, abs_tol=1e-10), "common shift mismatch")
        for family in FAMILIES:
            for k in ("ok", "base_tp", "control_only", "treated_only", "alarm_net", "hit_n", "target_n"):
                _check(sum(rows[label][k] for label in family) == all_[k], "group imbalance")
        out["groups"].extend(rows.values())


def analyze(data, *, seed=42, reps=2000):
    """Compute paired tiny-defect statistics. No files, model calls or routing decisions."""
    _check(se._int(seed) and seed >= 0 and se._int(reps) and reps > 0, "invalid seed or reps")
    reps = int(reps)
    buckets, swaps = _index(data)
    rng_a, rng_c = (np.random.default_rng(s) for s in np.random.SeedSequence(int(seed)).spawn(2))
    result = {k: [] for k in TABLES}
    for ds in sorted({d for d, _ in buckets}):
        totals = defaultdict(lambda: dict(sum=np.zeros((WIDTH, reps+1)), points={}))
        records = defaultdict(list)
        for _, product in sorted(pair for pair in buckets if pair[0] == ds):
            _product(result, ds, product, buckets[ds, product], swaps, reps, rng_a, rng_c, totals, records)
        for arm in ARMS:
            rows = [r for r in result["actual"] if r["dataset"] == ds and r["arm"] == arm]
            result["actual"].append(dict(dataset=ds, product="*", arm=arm, cut=None,
                **{k: sum(r[k] for r in rows) for k in rows[0]
                   if k not in ("dataset", "product", "arm", "cut")}))
        for (donor, arm), cell in totals.items():
            meta = dict(dataset=ds, arm=arm, donor=donor)
            _summaries(result, meta, cell, reps)
            _groups(result, meta, records[donor], cell["sum"])
    return result
