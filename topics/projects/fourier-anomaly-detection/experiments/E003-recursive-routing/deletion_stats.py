"""D133. Jointly retained vs deleted matched rows, on identical A image pairs."""
import math

import numpy as np

import propagation_stats as ps
import swap_effects as se


ARMS = ps.ARMS
TABLES = ("effects", "leave_one", "groups")
COMPONENTS = ("common", "drop", "interaction")
GROUPS = ("all", "no_hit", "hit", "treated_larger", "not_treated_larger")
LEVELS = ("base", "control", "treated")
RAW = ("score", "control_shift", "treated_shift", "base_score", "control_score", "treated_score")
CALL = ("alarm_pp", "control_alarm_shift_pp", "treated_alarm_shift_pp",
        "base_alarm_pp", "control_alarm_pp", "treated_alarm_pp")
_check = se._check


def _original(r, s, a):
    return r["base"][a], s["control_scores"][a]["common"], s["treated_scores"][a]["common"]


def _validate(r, s):
    _check("drop" in s, "missing deletion")
    d = s["drop"]
    if s["status"] != "ok":
        _check(d is None, "deletion without controls")
        return
    _check(isinstance(d, dict) and d.keys() == set(ARMS), "deletion layouts")
    for a, v in d.items():
        _check(isinstance(v, dict) and v.keys() == {"k", *LEVELS}, "deletion keys")
        h = int(s["hits"][a])
        k = (576 if a == "F" else 192) - 2*h
        _check(se._int(v["k"]) and v["k"] == k >= 0, "retained length")
        scores = tuple(v[key] for key in LEVELS)
        _check(all((isinstance(x, (float, np.floating)) and se._num(x)) if k else x is None
                   for x in scores), "invalid deletion readout")
        if not h:
            _check(scores == _original(r, s, a), "no-hit deletion changed a readout")


def _used(s, a):
    return s["status"] == "ok" and s["drop"][a]["k"] > 0


def _counts(records, a):
    n = len(records)
    ok = sum(s["status"] == "ok" for _, s, _ in records)
    lengths = [int(s["drop"][a]["k"]) for _, s, _ in records if _used(s, a)]
    return dict(n=n, ok=ok, insufficient_controls=n-ok, empty=ok-len(lengths), used=len(lengths),
                k_min=min(lengths, default=None), k_mean=se._mean(sum(lengths), len(lengths), 1.),
                k_max=max(lengths, default=None))


def _values(records, a, cuts=None):
    """Columns are eligible images. Broadcast the original calibration draw over both designs."""
    used = [(r, s, cut) for r, s, cut in records if _used(s, a)]
    original = np.array([_original(r, s, a) for r, s, _ in used], float).reshape(-1, 3)
    drop = np.array([[s["drop"][a][k] for k in LEVELS] for _, s, _ in used], float).reshape(-1, 3)
    levels = np.ascontiguousarray(np.stack((original.T, drop.T)))
    if cuts is None:
        alarms = levels > np.array([cut for _, _, cut in used], float)
    else:
        alarms = levels[:, :, None, :] > cuts[:, None]

    def contrasts(x):
        base, control, treated = (x[:, j] for j in range(3))
        parts = np.stack((control-treated, control-base, treated-base, base, control, treated), axis=1)
        return np.concatenate((parts, (parts[1]-parts[0])[None]))
    return contrasts(levels), contrasts(alarms.astype(np.int8))


def _product(sides, swaps, reps, rng_a, rng_c, cells, product):
    # Keep the D114j draw sequence even for products with zero eligible images.
    a, c = sides["A"], sides["calibration"]
    wa, wc = se._weights(a, reps, rng_a), se._weights(c, reps, rng_c)
    tiny = np.array([r["tiny"] for r in a], bool)
    wt = wa[:, tiny]
    rows = [r for r in a if r["tiny"]]
    for arm in ARMS:
        cuts = se._threshold(np.array([r["base"][arm] for r in c], float), wc)
        for d in (0, 1):
            records = [(r, swaps[r["id"]][d], cuts[0]) for r in rows]
            w = wt[:, np.array([_used(s, arm) for _, s, _ in records], bool)]
            raw, calls = _values(records, arm, cuts)
            z = np.array([[se._weighted(w, np.ascontiguousarray(v)) for v in (*x, *y)]
                          for x, y in zip(raw, calls, strict=True)])
            _check(np.allclose(z[:, 0], z[:, 1]-z[:, 2], rtol=1e-12, atol=1e-10)
                   and np.array_equal(z[:, 6], z[:, 7]-z[:, 8]), "two-side reconstruction")
            cell = cells[d, arm]
            cell["records"].extend(records)
            cell["den"] += w.sum(1)
            cell["num"] += z
            cell["points"][product] = z[:, :, 0].copy()


def _row(meta, counts, sums, den):
    """Point values for omissions/subgroups, paired intervals for the main table."""
    ci = sums.ndim == 2
    raw, calls = sums[0], sums[len(RAW)]
    row = dict(meta, **counts, score_sum=float(raw[0] if ci else raw), alarm_net=int(calls[0] if ci else calls))
    if ci:
        _check(counts["used"] == den[0], "pair count")
        row.update(reps=len(den)-1, valid=int(np.count_nonzero(den[1:])))
    for key, values in zip(RAW+CALL, sums, strict=True):
        scale = 100. if key in CALL else 1.
        if ci:
            interval = se._interval(values, den, scale)
            row[key] = interval["point"]
            prefix = "alarm" if key == "alarm_pp" else key
            for edge in ("lo", "hi"):
                row[prefix+"_"+edge] = interval[edge]
        else:
            row[key] = se._mean(values, den, scale)
    return row


def _spread(raw, calls):
    """Raw per-image spread and concentration, with zeros retained."""
    q = np.percentile(raw, [5, 50, 95]).tolist() if len(raw) else (None,)*3
    absolute = math.fsum(abs(raw))
    return dict(score_up=int((raw > 0).sum()), score_down=int((raw < 0).sum()),
                score_tied=int((raw == 0).sum()), score_p05=q[0], score_p50=q[1], score_p95=q[2],
                score_positive_sum=math.fsum(raw[raw > 0]), score_negative_sum=math.fsum(raw[raw < 0]),
                score_abs_sum=absolute, largest_abs_share=float(np.max(abs(raw)))/absolute if absolute else None,
                alarm_up=int((calls > 0).sum()), alarm_down=int((calls < 0).sum()))


def _transitions(row, calls):
    """Use actual paired alarm bits, relative to the base of the same design."""
    base, control, treated = calls[3:]
    for side, levels in (("control", control), ("treated", treated)):
        gain = loss = None
        if row["component"] != "interaction":
            gain = int(((base == 0) & (levels == 1)).sum())
            loss = int(((base == 1) & (levels == 0)).sum())
            _check(se._mean(gain-loss, row["used"], 100.) == row[side+"_alarm_shift_pp"],
                   "alarm shift reconstruction")
        row[side+"_gain"], row[side+"_loss"] = gain, loss


def _summaries(out, ds, donor, arm, cell):
    records, den, num = cell["records"], cell["den"], cell["num"]
    keys = [dict(dataset=ds, donor=donor, arm=arm, component=name) for name in COMPONENTS]
    counts = _counts(records, arm)
    for key, sums in zip(keys, num, strict=True):
        out["effects"].append(_row(key, counts, sums, den))

    for omit in cell["points"]:
        kept = [v for v in records if v[0]["product"] != omit]
        n = _counts(kept, arm)
        for j, key in enumerate(keys):
            sums = np.array([math.fsum(v[j, i] for name, v in cell["points"].items() if name != omit)
                             for i in range(len(RAW)+len(CALL))])
            row = _row(dict(key, omitted=omit), n, sums, n["used"])
            for field in RAW[:3]+CALL[:3]:
                i = (RAW+CALL).index(field)
                name = field.removesuffix("_pp")+"_reversed"
                row[name] = ps._reversed(num[j, i, 0], sums[i]) if n["used"] else None
            out["leave_one"].append(row)

    subsets = {k: [] for k in GROUPS}
    for rec in records:
        s = rec[1]
        subsets["all"].append(rec)
        subsets["hit" if s["hits"][arm] else "no_hit"].append(rec)
        if s["status"] == "ok":
            name = "treated_larger" if s["treated_sq"] > s["control_sq"] else "not_treated_larger"
            subsets[name].append(rec)
    for label, subset in subsets.items():
        n = _counts(subset, arm)
        raw, calls = _values(subset, arm)
        for j, key in enumerate(keys):
            sums = np.array([math.fsum(v) for v in (*raw[j], *calls[j])])
            if label == "all":
                _check(np.allclose(sums, num[j, :, 0], rtol=1e-12, atol=1e-10), "point reconstruction")
            row = _row(dict(key, group=label), n, sums, n["used"])
            row.update(_spread(raw[j, 0], calls[j, 0]))
            _transitions(row, calls[j])
            out["groups"].append(row)


def analyze(data, seed=42, reps=2000):
    """Score drop, common and their paired difference on ok pairs with nonempty retained layouts."""
    _check(se._int(seed) and seed >= 0 and se._int(reps) and reps > 0, "invalid seed or reps")
    reps = int(reps)
    buckets, swaps = ps._index(data)
    for r in data:
        for s in r["swaps"]:
            _validate(r, s)
    rng_a, rng_c = [np.random.default_rng(s) for s in np.random.SeedSequence(int(seed)).spawn(2)]
    out = {k: [] for k in TABLES}
    for ds in sorted({d for d, _ in buckets}):
        cells = {(d, a): dict(records=[], den=np.zeros(reps+1), points={},
                              num=np.zeros((len(COMPONENTS), len(RAW)+len(CALL), reps+1)))
                 for d in (0, 1) for a in ARMS}
        for _, product in sorted(key for key in buckets if key[0] == ds):
            _product(buckets[ds, product], swaps, reps, rng_a, rng_c, cells, product)
        for (d, a), cell in cells.items():
            _summaries(out, ds, d, a, cell)
    return out
