"""R137. Matched anchor-by-periphery crossings on the original R layout."""
import math

import numpy as np

import deletion_stats as ds
import propagation_stats as ps
import swap_effects as se


TABLES = ("effects", "leave_one", "groups")
ANCHORS = ("Q", "T", "C")
COMPONENTS = (*ANCHORS, "T-Q", "T-C", "C-Q")
SCOPES = ("hit", "all")
GROUPS = ("all", "hit", "no_hit", "hit_treated_larger", "hit_not_treated_larger", "hit_L", "hit_H")
FIELDS = ds.RAW + ds.CALL
_check = se._check


def _grid(r, s):
    """Rows Q, T, C. Within each, return ORIGINAL, CONTROL, TREATED periphery."""
    m = s["mix"]
    t, c = s["treated_scores"]["R"], s["control_scores"]["R"]
    return ((r["base"]["R"], c["common"], t["common"]),
            (t["local"], m["TC"], m["TT"]),
            (c["local"], m["CC"], m["CT"]))


def _validate(r, s):
    _check("mix" in s, "missing mix")
    m = s["mix"]
    if s["status"] != "ok":
        _check(m is None, "mix without controls")
        return
    keys = {"TT", "TC", "CT", "CC", "treated_energy", "control_energy"}
    _check(isinstance(m, dict) and m.keys() == keys and all(map(se._num, m.values())), "mix fields")
    _check(min(m["treated_energy"], m["control_energy"]) >= 0, "anchor energy")
    h = s["hits"]["R"]
    if not h:
        q, t, c = _grid(r, s)
        _check(q == t == c and m["treated_energy"] == m["control_energy"] == 0, "no-hit identity")
    if 2*h == 192:
        _check(all(b == x == y for b, x, y in _grid(r, s)), "empty periphery")


def _counts(records):
    n = len(records)
    ok = sum(s["status"] == "ok" for _, s, _ in records)
    return dict(n=n, ok=ok, used=ok, insufficient_controls=n-ok)


def _contrasts(levels):
    b, c, t = (levels[:, i] for i in range(3))
    parts = np.stack((c-t, c-b, t-b, b, c, t), axis=1)
    q, t_anchor, c_anchor = parts
    return np.stack((q, t_anchor, c_anchor, t_anchor-q, t_anchor-c_anchor, c_anchor-q))


def _values(records, cuts=None):
    matched = [v for v in records if v[1]["status"] == "ok"]
    x = np.array([_grid(r, s) for r, s, _ in matched], float).reshape(-1, 3, 3)
    levels = np.ascontiguousarray(x.transpose(1, 2, 0))
    if cuts is None:
        alarms = levels > np.array([cut for _, _, cut in matched], float)
    else:
        alarms = levels[:, :, None, :] > cuts[:, None]
    return _contrasts(levels), _contrasts(alarms.astype(np.int8))


def _product(sides, swaps, reps, rng_a, rng_c, cells, product):
    # Same two RNG streams and full product rosters as D114j, even when no tiny pairs survive.
    a, c = sides["A"], sides["calibration"]
    wa, wc = se._weights(a, reps, rng_a), se._weights(c, reps, rng_c)
    cuts = se._threshold(np.array([r["base"]["R"] for r in c], float), wc)
    wt = wa[:, np.array([r["tiny"] for r in a], bool)]
    for donor in (0, 1):
        rows = [(r, swaps[r["id"]][donor], cuts[0]) for r in a if r["tiny"]]
        for group in SCOPES:
            include = np.array([group == "all" or s["hits"]["R"] > 0 for _, s, _ in rows], bool)
            records = [v for v, keep in zip(rows, include, strict=True) if keep]
            valid = np.array([s["status"] == "ok" for _, s, _ in rows], bool)
            w = wt[:, include & valid]
            raw, calls = _values(records, cuts)
            z = np.array([[se._weighted(w, np.ascontiguousarray(v)) for v in (*x, *y)]
                          for x, y in zip(raw, calls, strict=True)])
            _check(np.allclose(z[:, 0], z[:, 1]-z[:, 2], rtol=1e-12, atol=1e-10)
                   and np.array_equal(z[:, 6], z[:, 7]-z[:, 8]), "side reconstruction")
            _check(np.allclose(z[3], z[4]+z[5], rtol=1e-12, atol=1e-10), "anchor reconstruction")
            cell = cells[donor, group]
            cell["records"].extend(records)
            cell["den"] += w.sum(1)
            cell["num"] += z
            cell["points"][product] = z[:, :, 0].copy()


def _summaries(out, meta, group, cell):
    records, den, num = cell["records"], cell["den"], cell["num"]
    keys = [dict(meta, group=group, component=k) for k in COMPONENTS]
    counts = _counts(records)
    for key, sums in zip(keys, num, strict=True):
        out["effects"].append(ds._row(key, counts, sums, den))
    for omit in cell["points"]:
        n = _counts([v for v in records if v[0]["product"] != omit])
        for j, key in enumerate(keys):
            sums = np.array([math.fsum(v[j, i] for name, v in cell["points"].items() if name != omit)
                             for i in range(len(FIELDS))])
            row = ds._row(dict(key, omitted=omit), n, sums, n["used"])
            for field in ds.RAW[:3]+ds.CALL[:3]:
                i = FIELDS.index(field)
                row[field.removesuffix("_pp")+"_reversed"] = (
                    ps._reversed(num[j, i, 0], sums[i]) if n["used"] else None)
            out["leave_one"].append(row)


def _groups(out, meta, cells):
    donor = meta["donor"]
    subsets = {key: [] for key in GROUPS}
    for rec in cells[donor, "all"]["records"]:
        r, s, _ = rec
        subsets["all"].append(rec)
        if not s["hits"]["R"]:
            subsets["no_hit"].append(rec)
            continue
        subsets["hit"].append(rec)
        subsets["hit_"+r["branch"]].append(rec)
        if s["status"] == "ok":
            m = s["mix"]
            larger = m["treated_energy"] > m["control_energy"]
            subsets["hit_treated_larger" if larger else "hit_not_treated_larger"].append(rec)
    for group, records in subsets.items():
        n = _counts(records)
        raw, calls = _values(records)
        for j, component in enumerate(COMPONENTS):
            sums = np.array([math.fsum(v) for v in (*raw[j], *calls[j])])
            if group in SCOPES:
                ref = cells[donor, group]["num"][j, :, 0]
                _check(np.allclose(sums, ref, rtol=1e-12, atol=1e-10), "point mismatch")
            key = dict(meta, group=group, component=component)
            row = ds._row(key, n, sums, n["used"])
            row.update(ds._spread(raw[j, 0], calls[j, 0]))
            positive, decline = raw[j, 0] > 0, raw[j, 2] < 0
            row.update(treated_down=int(decline.sum()), treated_up=int((raw[j, 2] > 0).sum()),
                       positive_with_decline=int((positive & decline).sum()),
                       positive_without_decline=int((positive & ~decline).sum()))
            if component in ANCHORS:
                ds._transitions(row, calls[j])
            else:
                row.update(dict.fromkeys(("control_gain", "control_loss", "treated_gain", "treated_loss")))
            out["groups"].append(row)


def analyze(data, seed=42, reps=2000, stop=lambda: None):
    """Original R threshold on every draw, paired across anchors, sides and donors."""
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
                _summaries(out, meta, group, cells[donor, group])
            _groups(out, meta, cells)
    return out
