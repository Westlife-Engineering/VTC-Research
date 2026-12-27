"""R142. Same R positions and peripheries, matched anchor doses in both directions."""
import math

import numpy as np

import anchor_mix_stats as am
import deletion_stats as ds
import propagation_stats as ps
import swap_effects as se


TABLES = (*am.TABLES, "energy")
ANCHORS = ("Q", "T", "t", "C", "c")
COMPONENTS = (*ANCHORS, "T-Q", "T-C", "t-c", "T-t", "C-c", "interaction")
SCOPES = am.SCOPES
GROUPS = (*am.GROUPS, "hit_forward_larger", "hit_forward_other",
          "hit_reverse_larger", "hit_reverse_other")
FIELDS = am.FIELDS
DOSE_KEYS = {a+b for a in ANCHORS[1:] for b in "QCT"}
_check = se._check


def _grid(r, s):
    # Q is the unmodified R137 anchor. Each row uses its own original periphery.
    return (am._grid(r, s)[0], *(tuple(s["dose"][a+b] for b in "QCT") for a in ANCHORS[1:]))


def _validate(r, s):
    am._validate(r, s)
    _check("dose" in s, "missing dose")
    d, e = s["dose"], s.get("dose_energy")
    if s["status"] != "ok":
        _check(d is None and e is None, "dose without controls")
        return
    _check(isinstance(d, dict) and d.keys() == DOSE_KEYS and all(map(se._num, d.values())), "dose grid")
    _check(isinstance(e, dict) and e.keys() == {*ANCHORS[1:], "nominal"}
           and all(se._num(x) and x >= 0 for x in e.values()), "dose energy")
    grid = _grid(r, s)
    h = s["hits"]["R"]
    if not h:
        _check(not any(e.values()), "energy without selected anchors")
    for a, levels in zip(ANCHORS[1:], grid[1:], strict=True):
        if e[a] == 0:
            _check(levels == grid[0], "unchanged anchor changed readout")
        if h == 96:
            _check(levels[0] == levels[1] == levels[2], "empty periphery")


def _contrasts(x):
    # Reuse R137's exact within-anchor contrasts for each direction.
    q, t, c, tq, tc, _ = am._contrasts(x[[0, 1, 3]])
    _, tr, cr, _, trcr, _ = am._contrasts(x[[0, 2, 4]])
    return (q, t, tr, c, cr, tq, tc, trcr, t-tr, c-cr, tc-trcr)


def _values(records, cuts=None):
    used = [v for v in records if v[1]["status"] == "ok"]
    x = np.array([_grid(r, s) for r, s, _ in used], float).reshape(-1, len(ANCHORS), 3)
    levels = np.ascontiguousarray(x.transpose(1, 2, 0))
    if cuts is None:
        alarms = levels > np.array([cut for _, _, cut in used], float)
    else:
        alarms = levels[:, :, None, :] > cuts[:, None]
    return _contrasts(levels), _contrasts(alarms.astype(np.int8))


def _product(sides, swaps, reps, rng_a, rng_c, cells, product):
    a, c = sides["A"], sides["calibration"]
    wa, wc = se._weights(a, reps, rng_a), se._weights(c, reps, rng_c)
    cuts = se._threshold(np.array([r["base"]["R"] for r in c], float), wc)
    wt = wa[:, np.array([r["tiny"] for r in a], bool)]
    for donor in (0, 1):
        rows = [(r, swaps[r["id"]][donor], cuts[0]) for r in a if r["tiny"]]
        ok = np.array([s["status"] == "ok" for _, s, _ in rows], bool)
        for group in SCOPES:
            include = np.array([group == "all" or s["hits"]["R"] > 0 for _, s, _ in rows], bool)
            records = [v for v, flag in zip(rows, include, strict=True) if flag]
            w = wt[:, include & ok]
            raw, calls = _values(records, cuts)
            z = np.array([[se._weighted(w, np.ascontiguousarray(v)) for v in (*x, *y)]
                          for x, y in zip(raw, calls, strict=True)])
            _check(np.allclose(z[:, 0], z[:, 1]-z[:, 2], rtol=1e-12, atol=1e-10)
                   and np.array_equal(z[:, 6], z[:, 7]-z[:, 8]), "side reconstruction")
            _check(np.allclose(z[-1], z[-3]-z[-2], rtol=1e-12, atol=1e-10), "direction interaction")
            cell = cells[donor, group]
            cell["records"].extend(records)
            cell["den"] += w.sum(1)
            cell["num"] += z
            cell["points"][product] = z[:, :, 0].copy()


def _summaries(out, key, cell):
    records, den, num = cell["records"], cell["den"], cell["num"]
    counts = am._counts(records)
    for name, sums in zip(COMPONENTS, num, strict=True):
        out["effects"].append(ds._row(dict(key, component=name), counts, sums, den))
    for omit in cell["points"]:
        n = am._counts([v for v in records if v[0]["product"] != omit])
        for j, component in enumerate(COMPONENTS):
            sums = np.array([math.fsum(v[j, i] for name, v in cell["points"].items() if name != omit)
                             for i in range(len(FIELDS))])
            row = ds._row(dict(key, component=component, omitted=omit), n, sums, n["used"])
            for field in ds.RAW[:3]+ds.CALL[:3]:
                i = FIELDS.index(field)
                row[field.removesuffix("_pp")+"_reversed"] = (
                    ps._reversed(num[j, i, 0], sums[i]) if n["used"] else None)
            out["leave_one"].append(row)


def _energy(out, key, n, records):
    valid = [s["dose_energy"] for _, s, _ in records if s["status"] == "ok"]
    nominal = math.fsum(e["nominal"] for e in valid)
    for a in ANCHORS[1:]:
        actual = math.fsum(e[a] for e in valid)
        errors = [float(e[a])-float(e["nominal"]) for e in valid]
        relative = [x/e["nominal"] for x, e in zip(errors, valid, strict=True) if e["nominal"]]
        out["energy"].append(dict(key, anchor=a, **n,
            nominal_sum=nominal, actual_sum=actual,
            relative_bias=(actual-nominal)/nominal if nominal else None,
            relative_abs=math.fsum(map(abs, errors))/nominal if nominal else None,
            mean_relative_bias=se._mean(math.fsum(relative), len(relative), 1.),
            mean_abs_relative=se._mean(math.fsum(map(abs, relative)), len(relative), 1.),
            max_abs_relative=max(map(abs, relative), default=None),
            zero_nominal=len(valid)-len(relative), actual_zero=sum(not e[a] for e in valid),
            zero_nominal_nonzero_actual=sum(not e["nominal"] and bool(e[a]) for e in valid),
            above_nominal=sum(x > 0 for x in errors), below_nominal=sum(x < 0 for x in errors)))


def _groups(out, meta, cells):
    donor = meta["donor"]
    subsets = {k: [] for k in GROUPS}
    for rec in cells[donor, "all"]["records"]:
        r, s, _ = rec
        subsets["all"].append(rec)
        if not s["hits"]["R"]:
            subsets["no_hit"].append(rec)
            continue
        subsets["hit"].append(rec)
        subsets["hit_"+r["branch"]].append(rec)
        if s["status"] == "ok":
            m, e = s["mix"], s["dose_energy"]
            larger = m["treated_energy"] > m["control_energy"]
            subsets["hit_treated_larger" if larger else "hit_not_treated_larger"].append(rec)
            subsets["hit_forward_larger" if e["T"] > e["C"] else "hit_forward_other"].append(rec)
            subsets["hit_reverse_larger" if e["t"] > e["c"] else "hit_reverse_other"].append(rec)
    for group, records in subsets.items():
        key = dict(meta, group=group)
        n = am._counts(records)
        _energy(out, key, n, records)
        raw, calls = _values(records)
        for j, component in enumerate(COMPONENTS):
            sums = np.array([math.fsum(v) for v in (*raw[j], *calls[j])])
            if group in SCOPES:
                ref = cells[donor, group]["num"][j, :, 0]
                _check(np.allclose(sums, ref, rtol=1e-12, atol=1e-10), "point mismatch")
            row = ds._row(dict(key, component=component), n, sums, n["used"])
            row.update(ds._spread(raw[j][0], calls[j][0]))
            positive, decline = raw[j][0] > 0, raw[j][2] < 0
            row.update(treated_down=int(decline.sum()), treated_up=int((raw[j][2] > 0).sum()),
                       positive_with_decline=int((positive & decline).sum()),
                       positive_without_decline=int((positive & ~decline).sum()))
            if component in ANCHORS:
                ds._transitions(row, calls[j])
            else:
                row.update(dict.fromkeys(("control_gain", "control_loss", "treated_gain", "treated_loss")))
            out["groups"].append(row)


def analyze(data, seed=42, reps=2000, stop=lambda: None):
    """Use original R calibration and a single pair of bootstrap streams for all contrasts."""
    _check(se._int(seed) and seed >= 0 and se._int(reps) and reps > 0, "invalid seed or reps")
    reps = int(reps)
    buckets, swaps = ps._index(data)
    for r in data:
        for s in r["swaps"]:
            _validate(r, s)
    rng_a, rng_c = [np.random.default_rng(s) for s in np.random.SeedSequence(int(seed)).spawn(2)]
    out = {k: [] for k in TABLES}
    for dataset in sorted({d for d, _ in buckets}):
        cells = {(d, g): dict(records=[], den=np.zeros(reps+1), points={},
                              num=np.zeros((len(COMPONENTS), len(FIELDS), reps+1)))
                 for d in (0, 1) for g in SCOPES}
        for _, product in sorted(k for k in buckets if k[0] == dataset):
            stop()
            _product(buckets[dataset, product], swaps, reps, rng_a, rng_c, cells, product)
        for donor in (0, 1):
            stop()
            meta = dict(dataset=dataset, donor=donor, arm="R")
            for group in SCOPES:
                _summaries(out, dict(meta, group=group), cells[donor, group])
            _groups(out, meta, cells)
    return out
