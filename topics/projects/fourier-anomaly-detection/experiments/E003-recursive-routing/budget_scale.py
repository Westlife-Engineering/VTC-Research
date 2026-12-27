"""D125. One exact, product-specific H translation versus the measured prefix effect."""
from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np

import budget_rank as rank
import budget_value as value
import paired as p
from paired import check


ARMS = ("parent", "shift", "centered", "actual")
METRICS = tuple(p.LIMIT)
KINDS = ("all", "tiny")
POLICIES = ("own", "fixed")
SIDES = ("all", "L", "H")
TABLES = ("rank", "task", "fits", "flows", "leave_product")
PARENT, ACTUAL = "r69_mad", "b109_H_short"


def config(name="D125"):
    base = rank.config()
    return dict(base, name=name, program="budget_scale.py", decision="records/D125.md",
                parents=[*base["parents"], "D124"],
                code=base["code"] +
                     ["records/D124.md", "budget_rank.py", "test_budget_scale.py", "BUDGET_SCALE.md"],
                outputs=["summary.json", *(k+".csv" for k in TABLES)])


def _ticks(parent, actual, cal_size):
    """Encode the observed binary fractions exactly, with room for n*x +/- sum(z-y)."""
    ratios = [float(x).as_integer_ratio() for row in (parent, actual) for x in row]
    unit = max(d for _, d in ratios)
    nums = [n*(unit//d) for n, d in ratios]
    bound = 3*max(map(abs, nums))*cal_size
    dtype = np.int64 if bound <= np.iinfo(np.int64).max else object
    return np.array(nums, dtype=dtype).reshape(2, -1), unit


def _fit(raw, h, wc):
    """Each draw jointly fits one H shift and all cutoffs. Zero shift at zero support."""
    choice = wc[:, h]
    n = choice.sum(1, dtype=np.int64)
    y, z = raw[:, h]
    sums = choice.astype(raw.dtype) @ (z-y) if h.any() else np.zeros(len(wc), raw.dtype)
    return sums, np.maximum(n, 1).astype(raw.dtype), n


def _real(num, den, unit):
    # Only for reporting. Neither order, equality nor > is decided by a displayed number.
    return np.array([int(a)/(unit*int(b)) for a, b in zip(num, den, strict=True)])


def _corners(raw, high, sums, den):
    y, z = raw
    base = den[:, None]*y
    yield base
    offset = sums[:, None]*high
    yield base+offset
    measured = den[:, None]*z
    yield measured-offset
    yield measured


def _take(x, order):
    return np.take_along_axis(x, order, axis=1)


def _threshold(scores, wc):
    order = scores.argsort(axis=1)
    count = _take(wc, order).cumsum(1)
    n = count[:, -1:]
    idx = (count >= n-n//20).argmax(1)
    ids = order[np.arange(len(wc)), idx]
    return scores[np.arange(len(wc)), ids]


def _wins(scores, high, y, tiny, w):
    """Twice wins by (all/tiny, total/LL/LH/HL/HH), one score row per bootstrap draw."""
    order = scores.argsort(axis=1)
    s = _take(scores, order)
    n = s.shape[1]
    diff = s[:, 1:] != s[:, :-1]
    split = np.arange(1, n)
    lo = np.maximum.accumulate(np.where(diff, split, 0), axis=1)
    hi = np.minimum.accumulate(np.where(diff, split, n)[:, ::-1], axis=1)[:, ::-1]
    lo, hi = np.pad(lo, ((0, 0), (1, 0))), np.pad(hi, ((0, 0), (0, 1)), constant_values=n)
    out = np.zeros((len(w), 2, 5), np.int64)
    for k, neg in enumerate((~high, high)):
        mass = _take(w*(neg & ~y), order)
        c = np.pad(mass.cumsum(1), ((0, 0), (1, 0)))
        # Number of normals strictly below plus number below or equal.
        twice = _take(c, lo)+_take(c, hi)
        for i, label in enumerate((y, tiny)):
            for j, pos in enumerate((~high, high)):
                out[:, i, 1+2*j+k] = (twice * _take(w*(pos & label), order)).sum(1)
    out[:, :, 0] = out[:, :, 1:].sum(2)
    return out


def _interval(name, draws):
    return {name+("_"+k if k != "point" else ""): v for k, v in p.interval(draws).items()}


def _fit_row(head, cal, h, y, z, n, mu, cuts):
    row = dict(**head, n_cal=len(cal), n_h=int(h.sum()),
               groups_h=len({s["group_id"] for s, hit in zip(cal, h) if hit}),
               supported=bool(n[0]), empty_draws=int((n[1:] == 0).sum()),
               applied_delta=float(mu[0]), **_interval("delta", np.where(n > 0, mu, np.nan)))
    for a, cut in zip(ARMS, cuts.T):
        row.update(_interval("cut_"+a, cut))
        if a != "parent":
            row.update(_interval("cut_"+a+"_delta", cut-cuts[:, 0]))
    row.update(_interval("cut_residual", cuts[:, 3]-cuts[:, 1]))
    # Raw H-only normal tails, descriptive. The actual product thresholds use both branches.
    def q95(scores):
        return float(np.sort(scores[h])[h.sum()-1-h.sum()//20]) if h.any() else None
    qy, qz = q95(y), q95(z)
    row.update(h95_parent=qy, h95_actual=qz,
               h95_excess=qz-qy-float(mu[0]) if h.any() else None,
               parent_ties=int((y == cuts[0, 0]).sum()), actual_ties=int((z == cuts[0, 3]).sum()))
    return row


def _product(head, rows, cal, w, wc, tables):
    """Same products, order, label strata and independent draw streams as paired.quality."""
    x = rows+cal
    m = len(rows)
    high = np.array([r["branch"] == "H" for r in x])
    y = np.array([r["long"] for r in x], float)
    z = np.where(high, [r["short"] for r in x], y)
    raw, unit = _ticks(y, z, int(wc.sum(1).max()))
    sums, den, n = _fit(raw[:, m:], high[m:], wc)
    mu = _real(sums, den, unit)
    cuts = np.empty((len(w), 4))
    gold = np.array([r["label"] for r in rows], bool)
    tiny = np.array([r["tiny"] for r in rows])
    neg = ~gold
    sides = np.array([np.ones(m, bool), ~high[:m], high[:m]])
    masks = (sides[:, None, :] & np.array([tiny, gold, neg])).reshape(-1, m)
    by_label = masks.T.astype(np.int64)
    sizes = w @ by_label
    pairs = 2*sizes[:, [1, 0]]*sizes[:, 2:3]
    wins = np.empty((len(w), 2, 5, 4), np.int64)
    counts = np.empty((len(w), 2, 9, 4), np.int64)
    point = np.empty((m, 2, 4), bool)
    for start in range(0, len(w), 96):
        b = slice(start, start+96)
        for a, keys in enumerate(_corners(raw, high, sums[b], den[b])):
            cut = _threshold(keys[:, m:], wc[b])
            if a == 0:
                base = cut
            cuts[b, a] = _real(cut, den[b], unit)
            for k, threshold in enumerate((cut, base)):
                alarm = keys[:, :m] > threshold[:, None]
                counts[b, k, :, a] = (w[b]*alarm) @ by_label
                if not start:
                    point[:, k, a] = alarm[0]
            wins[b, :, :, a] = _wins(keys[:, :m], high[:m], gold, tiny, w[b])
    check((wins[:, :, 1] == wins[:, :, 1, :1]).all(), "L rank changed")
    check((wins[:, :, 4, 0] == wins[:, :, 4, 1]).all() and
          (wins[:, :, 4, 2] == wins[:, :, 4, 3]).all(), "H rank changed")
    check((counts[:, 1, 3:6] == counts[:, 1, 3:6, :1]).all() and
          (point[sides[1], 1] == point[sides[1], 1, :1]).all(), "fixed L changed")
    for a, scores in ((0, y), (3, z)):
        check(np.array_equal(cuts[:, a], p.thresholds(scores[m:], wc)), "measured cutoff")
        for k, mask in enumerate((gold, tiny)):
            keep = neg | mask
            auc = p.auc(scores[:m][keep], mask[keep], w[:, keep])[0]
            check(np.array_equal(p.divide(wins[:, k, 0, a], pairs[:, k]), auc, equal_nan=True),
                  "measured AUROC")
    tables["fits"].append(_fit_row(head, cal, high[m:], y[m:], z[m:], n, mu, cuts))
    for policy, bits in zip(POLICIES, point.transpose(1, 0, 2)):
        flows = Counter((r["branch"], p.label(r), "".join(str(int(v)) for v in code))
                        for r, code in zip(rows, bits))
        tables["flows"].extend(dict(**head, policy=policy, branch=b, kind=t, bits=code, n=num)
                               for (b, t, code), num in sorted(flows.items()))
    return dict(name=head["product"], sizes=sizes, counts=counts, wins=wins, pairs=pairs,
                point=point, masks=masks, groups=np.array([r["group_id"] for r in rows]),
                supported=bool(n[0]), usable=n > 0)


def _effects(vals, supported):
    """Contrasts on the same draws. Zero-shift fallback remains part of the full rule."""
    base, shift, centered, actual = vals.T
    contrasts = dict(actual_delta=actual-base, shift_delta=shift-base, centered_delta=centered-base,
                     residual=actual-shift, interaction=(actual-shift)-(centered-base))
    row = {name: float(v) if np.isfinite(v) else None for name, v in zip(ARMS, vals[0])}
    for name, v in contrasts.items():
        row.update(_interval(name, v))
    for name in ("shift_delta", "centered_delta", "residual"):
        keep = supported if supported[0] else np.zeros_like(supported)
        extra = _interval("supported_"+name, np.where(keep, contrasts[name], np.nan))
        extra.pop("supported_"+name)
        row.update(extra)
    return row


def _transitions(parts, policy, k):
    codes = np.concatenate([u["point"][u["masks"][k], policy] for u in parts])
    groups = np.concatenate([u["groups"][u["masks"][k]] for u in parts])
    parent, shift, _, actual = codes.T
    right = k % 3 != 2
    changed = actual != parent
    row = dict(n=len(codes), groups=len(set(groups)), changed_groups=len(set(groups[changed])))
    for arm, alarm in zip(ARMS, codes.T):
        row[arm+"_alarms"] = int(alarm.sum())
        if arm == "parent":
            continue
        new = alarm != parent
        for tag, ok in (("rescued", alarm == right), ("lost", alarm != right)):
            row[arm+"_"+tag] = int((new & ok).sum())
            if arm != "actual":
                row[arm+"_same_"+tag] = int((new & ok & changed).sum())
    row["actual_shift_disagree"] = int((actual != shift).sum())
    return row


def _leave(ds, parts, tables):
    """Exact point fractions for deletion signs. Each rate uses its original denominator."""
    from fractions import Fraction
    def record(meta, num, den):
        x, n = sum(num), sum(den)
        for u, d, size in zip(parts, num, den):
            value = (x-d)/(n-size) if n != size else None
            before = x/n if n else None
            tables["leave_product"].append(dict(dataset=ds, **meta, removed=u["name"],
                original=float(before) if n else None, point=float(value) if value is not None else None,
                reversal=bool(value*before < 0) if value is not None else None,
                to_zero=bool(value == 0 and before) if value is not None else None))
    for effect, a, b in (("actual_delta", 3, 0), ("shift_delta", 1, 0), ("centered_delta", 2, 0),
                         ("residual", 3, 1)):
        for k, kind in enumerate(KINDS):
            den = [int(u["pairs"][0, k]) for u in parts]
            for j, cell in enumerate(rank.CELLS):
                diff = [int(u["wins"][0, k, j, a]-u["wins"][0, k, j, b]) for u in parts]
                record(dict(policy="rank", endpoint=kind, cell=cell, effect=effect),
                       [Fraction(100*d, n) if n else Fraction() for n, d in zip(den, diff)],
                       [int(n > 0) for n in den])
        for k, metric in enumerate(METRICS):
            record(dict(policy="own", endpoint=metric, cell="all", effect=effect),
                   [Fraction(100*int(u["counts"][0, 0, k, a]-u["counts"][0, 0, k, b])) for u in parts],
                   [int(u["sizes"][0, k]) for u in parts])


def _aggregate(ds, parts, tables):
    eligible = sum((u["pairs"] > 0).astype(np.int64) for u in parts)
    gains = sum(np.nan_to_num(p.divide(u["wins"], u["pairs"][:, :, None, None])) for u in parts)
    auc = 100*p.divide(gains, eligible[:, :, None, None])
    sizes = sum(u["sizes"] for u in parts)
    rates = 100*p.divide(sum(u["counts"] for u in parts), sizes[:, None, :, None])
    supported = np.logical_and.reduce([u["usable"] for u in parts])
    meta = dict(dataset=ds, products=len(parts), missing_h=sum(not u["supported"] for u in parts),
                empty_draws=int((~supported[1:]).sum()))
    for k, kind in enumerate(KINDS):
        for j, cell in enumerate(rank.CELLS):
            tables["rank"].append(dict(**meta, kind=kind, cell=cell, eligible=int(eligible[0, k]),
                                        **_effects(auc[:, k, j], supported)))
    for pi, policy in enumerate(POLICIES):
        for j, branch in enumerate(SIDES):
            for k, metric in enumerate(METRICS):
                col = j*3+k
                row = dict(**meta, policy=policy, branch=branch, endpoint=metric,
                           **_effects(rates[:, pi, col], supported), **_transitions(parts, pi, col))
                check(row["n"] == sizes[0, col], "wrong denominator")
                tables["task"].append(row)
    _leave(ds, parts, tables)


def evaluate(items, *, stop=lambda: None):
    parts, datasets = value._index(items)
    rng, rng_cal = map(np.random.default_rng, np.random.SeedSequence(p.SEED).spawn(2))
    tables = {k: [] for k in TABLES}
    for ds, keys in datasets.items():
        records = []
        for _, name in keys:
            stop()
            data = parts[ds, name, "A"]
            cal = parts[ds, name, "calibration"]
            w = p.weights(data, rng)[0][:p.BASE]
            wc = p.weights(cal, rng_cal)[0][:p.BASE]
            records.append(_product(dict(dataset=ds, product=name), data, cal, w, wc, tables))
        _aggregate(ds, records, tables)
    return tables


def _check_interval(row, field, official):
    for key in ("point", "lo", "hi", "valid"):
        expected = official[key]
        rank._close(row[field if key == "point" else field+"_"+key],
                    float(expected) if expected not in ("", None) else None)


def validate(out, summary, details, compact):
    check((summary["split"], summary["seed"], summary["resamples"]) == ("A", 42, 2000), "S109")
    true = {(x["dataset"], x["kind"], x["cell"]): x for x in compact
            if (x["candidate"], x["reference"]) == (ACTUAL, PARENT)}
    for row in out["rank"]:
        ref = true.pop((row["dataset"], row["kind"], row["cell"]))
        _check_interval(row, "actual_delta", ref)
        for arm, side in (("parent", "reference_pp"), ("actual", "candidate_pp")):
            rank._close(row[arm], float(ref[side]) if ref[side] not in (None, "") else None)
    check(not true, "missing D124 rank rows")
    cuts = {p.product(q): q["thresholds"] for q in details["products"]}
    for row in out["fits"]:
        ref = cuts.pop(p.product(row))
        _check_interval(row, "cut_parent", ref[PARENT])
        _check_interval(row, "cut_actual", ref[ACTUAL])
    check(not cuts, "missing cutoffs")
    quality = {(x["dataset"], x["arm"]): x for x in summary["quality"]}
    pairs = {x["dataset"]: x for x in summary["pairs"]
             if (x["candidate"], x["reference"]) == (ACTUAL, PARENT)}
    n = 0
    for row in out["task"]:
        if row["branch"] != "all":
            continue
        k, ds = row["endpoint"], row["dataset"]
        own = row["policy"] == "own"
        pair = pairs[ds]
        _check_interval(row, "actual_delta", (pair if own else pair["fixed_threshold"])[k])
        if own:
            for arm, tag in (("parent", PARENT), ("actual", ACTUAL)):
                q = quality[ds, tag]
                check(row[arm+"_alarms"] == q["numerator"][k] and row["n"] == q["denominator"][k],
                      "S109 endpoint")
            for key in ("rescued", "lost"):
                check(row["actual_"+key] == pair["transitions"][k][key], "S109 transitions")
        n += 1
    return dict(rank=len(out["rank"]), products=len(out["fits"]), endpoints=n)


def main(path):
    import study as st
    from budget_effects import inputs
    state = st.get(path)
    cfg = state["config"]
    check(cfg == config(state["name"]) and (p.SEED, p.REPS) == (42, 2000), "unregistered design")
    previous = st.get(st.path_for("D124", "out/summary.json"))
    check(previous["split"] == "A" and previous["samples"] == state["samples"] and
          previous["parents"] == {k: state["receipts"][k] for k in cfg["parents"] if k != "D124"},
          "D124 provenance")
    score = st.get(st.path_for("S109", "out/audit.json"))
    check(score["evaluator"] == state["code"]["paired.py"], "different evaluator")
    out = evaluate(inputs(cfg), stop=st.check_stop)
    with st.path_for("D124", "out/compact.csv").open() as f:
        checks = validate(out, st.get(st.path_for("S109", "out/summary.json")),
                          st.get(st.path_for("S109", "out/details.json")), csv.DictReader(f))
    target = path.parent/"out"
    target.mkdir()
    for key, rows in out.items():
        json.dumps(rows, allow_nan=False)
        with (target/(key+".csv")).open("x") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    st.put(target/"summary.json", dict(split="A", seed=p.SEED, reps=p.REPS, samples=state["samples"],
           parents=state["receipts"], checks=checks, arms=ARMS,
           counts={k: len(rows) for k, rows in out.items()}), new=True)


def export(tag="D125"):
    from reference_tables import Export
    ex = Export(tag)
    summary = ex.source(tag, "summary.json")
    check(summary["split"] == "A" and summary["arms"] == list(ARMS), "unexpected scale report")
    for table in TABLES:
        rows = ex.source(tag, table+".csv")
        check(len(rows) == summary["counts"][table], "table size")
        ex.add(table, rows)
    ex.end()


if __name__ == "__main__":
    if sys.argv[1] == "export":
        from control import lock
        with lock("timing", shared=True):
            export(*sys.argv[2:])
    else:
        main(Path(sys.argv[1]))
