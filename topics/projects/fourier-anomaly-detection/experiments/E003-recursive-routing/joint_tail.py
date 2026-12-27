"""D121. One offline test of extra early decisions on the unresolved D112 population."""
from __future__ import annotations

from collections import defaultdict
import csv
import math
from pathlib import Path
import sys

import numpy as np

import action_matrix as am
import cascade_review as cr
import detector_score as ds
import joint_tail_core as core
from joint_tail_core import PARENT, LOW, UNION, HIGH, NEW, RULES
import paired as p
import study as st
from tables import output, render
import tail_exit as ex
import tail_review as tr


METHODS = (am.P, am.M, *RULES)
EXTENSIONS = [(a, PARENT) for a in NEW] + [(LOW, UNION)]
PAIRS = [(a, b) for a in RULES for b in (am.P, am.M)] + EXTENSIONS
TABLES = ("quality", "pairs", "products", "omitted", "cost", "cuts", "increment", "admission", "work")


def config(name="D121"):
    return dict(name=name, program="joint_tail.py", kind="analysis", decision="records/D121.md",
                parents=["D95", "D96", "D112"], samples=["A", "calibration", "latency_A"],
                code=["joint_tail_core.py", "test_joint_tail.py", "cascade_review.py", "cascade_exit.py",
                      "tail_review.py", "tail_exit.py", "action_matrix.py", "detector_score.py", "handoff_band.py",
                      "paired.py", "tables.py", "reference_tables.py", "review_tables.py", "STATS.md"],
                seed=p.SEED, resamples=p.REPS, rules=RULES, pairs=[list(pair) for pair in PAIRS],
                reserve_bytes=100_000_000, outputs=["summary.json", "alarms.npz", *(k+".csv" for k in TABLES)])


def normal(fit, cal, wc, groups, requests):
    """Check all positive-weight decisions. Predict each held-out group with its own refit."""
    a, b, y = cal
    assert len(groups) > 1 and wc.shape == (p.BASE+len(groups), len(y))
    assert (wc[0] == 1).all() and fit.cut[0] == am.cut(y)
    held = np.empty(len(y), int)
    for j, g in enumerate(sorted(groups)):
        held[groups[g]] = p.BASE+j
    assert not wc[held, np.arange(len(y))].any()
    first, loo = {}, {arm: np.full(len(y), -1, np.int8) for arm in RULES}
    for i in range(0, len(wc), 128):
        sl = slice(i, i+128)
        block = fit.take(sl)
        live = wc[sl] > 0
        cols = np.flatnonzero((held >= i) & (held < i+len(block.cut)))
        for arm, (flag, stage) in core.apply(block, a, b, y).items():
            assert not (live & (flag != (y > block.cut[:, None]))).any()
            assert not (live & (stage != 1) & (y == block.cut[:, None])).any()
            if i == 0:
                first[arm] = stage[0].copy()
            loo[arm][cols] = stage[held[cols]-i, cols]
    late = y > fit.cut[held]
    call = {arm: (z == 2) | ((z == 1) & late) for arm, z in loo.items()}
    out = {}
    for arm, z in loo.items():
        assert (z >= 0).all()
        pred, ref = call[arm], call[PARENT]
        r = requests[arm]
        assert (r.cut, r.lower, r.upper) == (fit.cut[0], fit.lower[0], fit.upper[0])
        assert r.table.nbytes <= 16*len(y)
        out[arm] = dict(cal_n=len(y), cal_fp=int((y > r.cut).sum()), cal_ties=int((y == r.cut).sum()),
            cal_low=int((first[arm] == 0).sum()), cal_high=int((first[arm] == 2).sum()),
            cut=r.cut, lower=r.lower, upper=r.upper, groups=len(groups),
            loo_low=int((z == 0).sum()), loo_high=int((z == 2).sum()),
            loo_fp=int(pred.sum()), loo_parent=int(late.sum()), loo_added=int((pred & ~late).sum()),
            loo_removed=int((~pred & late).sum()), loo_added_vs_d16=int((pred & ~ref).sum()),
            loo_removed_vs_d16=int((~pred & ref).sum()), knots=len(r.table), table_bytes=r.table.nbytes)
    old = tr.normal_check(b, y, wc, groups, fit.cut, fit.lower, fit.upper, "both")
    assert all(out[PARENT][k] == v for k, v in old.items())
    return out


def scheduled(query, stage, base, late, y):
    """Expected correctness on reference-pending slots only. Other slots have weight zero."""
    assert np.array_equal(stage[base != 1], base[base != 1])
    groups = p.bucket(range(len(query)), lambda i: query[i]["group_id"])
    strata = defaultdict(list)
    for ix in groups.values():
        live = [i for i in ix if base[i] == 1]
        if live:
            strata[len(ix), len(live)].extend(live)
    expected = np.zeros(len(y))
    movable = np.zeros(len(y), bool)
    for live in strata.values():
        counts = np.bincount(stage[live], minlength=3)
        movable[live] = np.count_nonzero(counts) > 1
        expected[live] = (counts[0]*(~y[live]) + counts[1]*(late[live] == y[live])
                          + counts[2]*y[live])/len(live)
    return expected, movable


def increment(query, arm, ref, stages, flags, y, masks):
    """Match the new stops against a random allocation at the same remaining budget."""
    stage, base = stages[arm], stages[ref]
    late = flags[am.P]
    live = base == 1
    expected, movable = scheduled(query, stage, base, late, y)
    high = arm == HIGH
    added = live & (stage != 1)
    assert np.array_equal(flags[ref][live], late[live])
    assert np.all(stage[added] == (2 if high else 0))
    assert np.array_equal(flags[ref][~added], flags[arm][~added])
    # If the replacement decision is constant, only disagreements can change accuracy.
    mutable = live & (late != high)
    fixable, exposed = mutable & (y == high), mutable & (y != high)
    ambiguous = (stages[LOW] == 0) & (stages[HIGH] == 2)
    for size, m in masks.items():
        slots = live & m
        correct = int((flags[arm][slots] == y[slots]).sum())
        shuffled = math.fsum(expected[slots])
        save = int((added & m).sum())
        rescued = int((added & m & fixable).sum())
        lost = int((added & m & exposed).sum())
        assert correct - int((flags[ref][slots] == y[slots]).sum()) == rescued-lost
        yield dict(size=size, n=int(m.sum()), pending=int(slots.sum()), extra_skip=save,
                   movable=int(movable[slots].sum()), correct=correct, shuffled=shuffled,
                   net_correct=correct-shuffled, fixable=int(fixable[slots].sum()),
                   exposed=int(exposed[slots].sum()), rescued=rescued, lost=lost,
                   conflicting=int(ambiguous[slots].sum()), conflicting_positive=int((ambiguous & slots & y).sum()))


def diagnostics(query, flags, stages, y, tiny, timed, common, tables):
    masks = cr.masks(y, tiny, timed)
    extra = {}
    for arm, ref in EXTENSIONS:
        for row in increment(query, arm, ref, stages, flags, y, masks):
            tables["increment"].append(dict(**common, arm=arm, reference=ref, **row))
            if ref == PARENT:
                extra[arm, row["size"]] = row
    parent = {r["size"]: r for r in tr.per_cost(query, flags[PARENT], stages[PARENT], flags[am.P], y, tiny, timed)}
    for arm, stage in stages.items():
        for size, mask in masks.items():
            n = int(mask.sum())
            calls = int((mask & (stage == 1)).sum())
            d8 = parent[size]["calls"]
            if arm == PARENT:
                row = parent[size]
            else:
                change = extra[arm, size]
                assert change["pending"] == d8 == calls + change["extra_skip"]
                wins = int((flags[arm][mask] == y[mask]).sum())
                low, high = mask & (stage == 0), mask & (stage == 2)
                row = dict(size=size, low=int(low.sum()), high=int(high.sum()), calls=calls,
                           low_fn=int((low & y).sum()), high_fp=int((high & ~y).sum()),
                           continued_error=int((mask & (stage == 1) & (flags[arm] != y)).sum()),
                           correct=wins, wrong=n-wins, **ds.outcome(mask, y, flags[arm], flags[am.P]),
                           shuffled=wins-change["net_correct"], net_correct=change["net_correct"],
                           movable=change["movable"])
            assert row["n"] == row["low"]+row["high"]+calls == n
            assert row["wrong"] == row["low_fn"]+row["high_fp"]+row["continued_error"]
            tables["cost"].append(dict(**common, arm=arm, **row, field8=d8, field16=n,
                field24=calls, field_merger=calls, exit8=0, exit16=n-calls, exit32=0,
                vision_layers=16*(n+calls), lm_rows=229*calls, lm_layer_rows=28*229*calls))


def audit_visible(request, xs, flag, stage):
    """The compact scalar policy must not touch a feature past the first exit."""
    a, b, y = xs
    for i in range(len(y)):
        touched = []
        def get(name, v):
            touched.append(name)
            return v[i]
        alarm, key = core.decide(request, b[i], lambda: get("d8", a), lambda: get("late", y))
        extra = request.arm != PARENT and request.lower <= b[i] <= request.upper
        assert touched == (["d8"] if extra else []) + (["late"] if stage[i] == 1 else [])
        assert key == (stage[i], y[i] if stage[i] == 1 else b[i])
        assert alarm == flag[i] == (key > (1, request.cut))


def product(d, name, rows, ai, ci, fields, timed, rng):
    query, cal = ([rows[i] for i in ix] for ix in (ai, ci))
    assert all(r["role"] == "A" for r in query)
    assert all(r["role"] == "calibration" and not r["label"] for r in cal)
    w = p.weights(query, rng[0])[0][:p.BASE]
    wc, groups, _ = p.weights(cal, rng[1])
    y = np.array([r["label"] for r in query], bool)
    tiny = np.array([r["tiny"] for r in query], bool)
    assert not np.any(tiny & ~y)
    masks = tiny, y, ~y
    den = np.column_stack([w[:, m].sum(1) for m in masks])
    valid = (den[:, 1] > 0) & (den[:, 2] > 0)
    common = dict(dataset=d, product=name)
    result, flags, stages, work = {}, {}, {}, {}
    tables = defaultdict(list)

    def add(arm, flag, auc):
        assert flag.shape == w.shape and flag.dtype == bool and arm not in result
        assert np.array_equal(valid, np.isfinite(auc))
        num = np.column_stack([(w[:, m]*flag[:, m]).sum(1) for m in masks])
        flags[arm] = flag[0].copy()
        result[arm] = np.column_stack((num, np.nan_to_num(auc))), np.column_stack((den, valid))
        tables["products"].append(dict(**common, arm=arm, **dict(zip(ds.STATS, num[0].tolist())),
                                       **dict(zip(ds.DEN, den[0].tolist())), auc=float(auc[0]) if valid[0] else None))

    axes = ("d8", "d16", am.P)
    cs, xs = (tuple(fields[k][ix] for k in axes) for ix in (ci, ai))
    fit = core.fit(*cs, wc)
    assert np.array_equal(fit.cut, p.thresholds(cs[2], wc))
    for arm in (am.P, am.M):
        x = fields[arm]
        t = fit.cut if arm == am.P else p.thresholds(x[ci], wc)
        add(arm, x[ai] > t[:p.BASE, None], p.auc(x[ai], y, w)[0])
    requests = {arm: core.prepare(arm, *cs) for arm in RULES}
    for arm, row in normal(fit, cs, wc, groups, requests).items():
        tables["cuts"].append(dict(**common, arm=arm, first="d16", second=am.P, rule=RULES[arm], **row))
    point = fit.take(slice(None, p.BASE))
    outputs = core.apply(point, *xs)
    old, depth = ex.apply(xs[1], xs[2], point.cut, point.lower, point.upper, "both")
    assert np.array_equal(old, outputs[PARENT][0]) and np.array_equal(depth, outputs[PARENT][1])
    assert np.all(outputs[LOW][0] <= outputs[UNION][0])
    assert np.all(outputs[UNION][0] <= old) and np.all(old <= outputs[HIGH][0])
    for arm, (flag, level) in outputs.items():
        audit_visible(requests[arm], xs, flag[0], level[0])
        add(arm, flag, ex.auc(xs[1], xs[2], level, y, weights=w))
        stages[arm] = level[0].copy()
        work[arm] = np.column_stack((w.sum(1), (w*(level != 1)).sum(1)))
    diagnostics(query, flags, stages, y, tiny, timed[ai], common, tables)
    return result, flags, stages, work, tables


def rollup(table, keys):
    for k, group in p.bucket(table, lambda row: tuple(row[key] for key in keys)).items():
        total = dict(zip(keys, k), product="*")
        total.update({field: sum(r[field] for r in group) for field in group[0] if field not in total})
        table.append(total)


def aggregate(parts, work, rows, tables, seen):
    rollup(tables["cost"], ("dataset", "arm", "size"))
    rollup(tables["increment"], ("dataset", "arm", "reference", "size"))
    for r in tables["cost"]:
        r.update(first="d16", second=am.P, rule=RULES[r["arm"]],
                 shuffle_ref=am.P if r["arm"] == PARENT else PARENT)
    cost = {(r["dataset"], r["arm"], r["size"]): r for r in tables["cost"] if r["product"] == "*"}
    for d in am.DS:
        v = ds.amounts(parts[d], METHODS)
        take = [i for i, r in enumerate(rows) if r["role"] == "A" and r["dataset"] == d]
        y = np.array([rows[i]["label"] for i in take], bool)
        tiny = np.array([rows[i]["tiny"] for i in take], bool)
        for arm in METHODS:
            num, den, quality = v[arm]
            assert tuple(den[0, [2, 1, 0]]) == am.COUNTS[d]
            assert am.count(seen[arm][take] == 1, y, tiny) == tuple(num[0, [2, 1, 0]])
            for j, metric in enumerate(ds.END):
                tables["quality"].append(dict(dataset=d, arm=arm, metric=metric,
                    numerator=float(num[0, j]), denominator=int(den[0, j]), **p.interval(quality[:, j])))
        for a, b in PAIRS:
            delta = v[a][2]-v[b][2]
            for j, metric in enumerate(ds.END):
                row = dict(dataset=d, candidate=a, reference=b, metric=metric, **p.interval(delta[:, j]))
                if j < 3:
                    change = ds.outcome((tiny, y, ~y)[j], y, seen[a][take] == 1, seen[b][take] == 1)
                    assert (change["rescued"]-change["lost"])*(-1 if j == 2 else 1) == (
                        v[a][0][0, j]-v[b][0][0, j])
                    row.update(change)
                tables["pairs"].append(row)
        tables["omitted"].extend(ds.omit_rows(parts[d], METHODS, d))
        skip = {am.P: np.zeros(p.BASE)}
        for a in RULES:
            n, count = sum(block[a] for block in work[d].values()).T
            c = cost[d, a, "all"]
            assert n[0] == c["n"] and n[0]-count[0] == c["calls"]
            assert 32*n[0]-16*count[0] == c["vision_layers"]
            skip[a] = count/n
        for a, b in [*[(a, am.P) for a in RULES], *EXTENSIONS]:
            saved = skip[a]-skip[b]
            assert np.all(saved >= 0)
            for metric, value in (("lm_skip_pct", 100*saved), ("saved_vision_layers_per_image", 16*saved)):
                tables["work"].append(dict(dataset=d, candidate=a, reference=b, metric=metric,
                                           **p.interval(value)))
    return admission(tables, cost)


def admission(tables, cost):
    pairs = {(r["dataset"], r["candidate"], r["reference"], r["metric"]): r for r in tables["pairs"]}
    extra = {(r["dataset"], r["arm"], r["reference"], r["size"]): r for r in tables["increment"]
             if r["product"] == "*"}
    for d in am.DS:
        for a in RULES:
            def guard(ref, ci=False):
                for metric, limit in p.LIMIT.items():
                    key = ("hi" if limit > 0 else "lo") if ci else "point"
                    val = pairs[d, a, ref, metric][key]
                    if val is None or (val > limit+1.e-10 if limit > 0 else val < limit-1.e-10):
                        return False
                return True
            ref = am.P if a == PARENT else PARENT
            full, timed = cost[d, a, "all"], cost[d, a, "timed"]
            assert timed["n"] == 100
            saved = timed["n"]-timed["calls"]
            quarter, advantage = saved >= 25, full["net_correct"] > 1.e-9
            basic = guard(am.P) and guard(ref) and quarter and advantage
            if a in NEW:
                assert full["net_correct"] == extra[d, a, PARENT, "all"]["net_correct"]
                assert saved == cost[d, PARENT, "timed"]["exit16"]+extra[d, a, PARENT, "timed"]["extra_skip"]
            additional = extra[d, a, UNION, "timed"]["extra_skip"] if a == LOW else None
            conditional = extra[d, a, UNION, "all"]["net_correct"] if a == LOW else None
            distinct = guard(UNION) and additional > 0 and conditional > 1.e-9 if a == LOW else None
            tables["admission"].append(dict(dataset=d, arm=a, teacher=am.P, mode=RULES[a],
                parent_ok=guard(ref), p61_ok=guard(am.P), ci_ok=guard(ref, True) and guard(am.P, True),
                skipped=full["n"]-full["calls"], n=full["n"], timed_n=timed["n"], timed_skip=saved,
                net_correct=full["net_correct"], quarter=quarter, majority=2*saved > timed["n"],
                advantage=advantage, basic=basic, shuffle_ref=ref, timed_extra_vs_union=additional,
                net_vs_union=conditional, union_ok=guard(UNION) if a == LOW else None, distinct=distinct,
                potential=basic and (a != LOW or distinct)))
    return {a: all(r["potential"] for r in tables["admission"] if r["arm"] == a) for a in RULES}


def check_previous(seen, ids, tables):
    controls = (am.P, am.M, PARENT)
    with np.load(st.path_for("D112", "out/alarms.npz"), allow_pickle=False) as obj:
        assert np.array_equal(ids, obj["ids"])
        methods, original = list(obj["methods"]), obj["alarms"]
        assert original.shape == (len(ids), len(methods)) and len(methods) == len(set(methods))
        for a in controls:
            assert np.array_equal(seen[a], original[:, methods.index(a)])
    counts = {}
    for name, columns, expected in (
            ("quality", ("dataset", "arm", "metric"), 24),
            ("pairs", ("dataset", "candidate", "reference", "metric"), 16),
            ("cuts", ("dataset", "product", "arm"), 27),
            ("cost", ("dataset", "product", "arm", "size"), 145),
            ("admission", ("dataset", "arm"), 2)):
        def key(r):
            return tuple(r[k] for k in columns)
        with st.path_for("D112", "out/"+name+".csv").open() as f:
            previous = list(csv.DictReader(f))
        original = {key(r): r for r in previous}
        assert len(original) == len(previous)
        checked = set()
        for row in tables[name]:
            if row.get("arm", row.get("candidate")) not in controls:
                continue
            k = key(row)
            assert k not in checked
            for field, value in original[k].items():
                if field not in row:
                    assert name == "pairs" and row["metric"] == "macro_auroc" and value == ""
                else:
                    assert value == str(render(row[field])), (name, k, field, row[field], value)
            checked.add(k)
        assert len(checked) == expected, name
        counts[name] = len(checked)
    return counts


def main(path):
    path = Path(path)
    state = st.get(path)
    assert state["config"] == config(state["name"])
    # Reuse D117's parent-chain, ID, timing subset and score checks. No D117 predictions.
    rows, fields, timed, ids = cr.inputs(state)
    rng = [np.random.default_rng(s) for s in np.random.SeedSequence(p.SEED).spawn(2)]
    parts, work, tables = defaultdict(dict), defaultdict(dict), defaultdict(list)
    seen = {a: np.zeros(len(rows), np.int8) for a in METHODS}
    levels = {a: np.full(len(rows), -1, np.int8) for a in RULES}
    for d, name, ai, ci in am.grouped(rows):
        st.check_stop()
        result, flags, stages, effort, block = product(d, name, rows, ai, ci, fields, timed, rng)
        assert set(result) == set(flags) == set(METHODS) and name not in parts[d]
        assert set(stages) == set(effort) == set(RULES)
        parts[d][name], work[d][name] = result, effort
        for arm, values in flags.items():
            seen[arm][ai] = 2*values.astype(np.int8)-1
        for arm, values in stages.items():
            levels[arm][ai] = values
        for key, records in block.items():
            tables[key].extend(records)
        print(d, name, len(ai), len(ci), flush=True)
    active = np.array([r["role"] == "A" for r in rows])
    assert active.sum() == 2381 and all(np.array_equal(z != 0, active) for z in seen.values())
    assert all(np.array_equal(z >= 0, active) for z in levels.values())
    passed = aggregate(parts, work, rows, tables, seen)
    checked = check_previous(seen, ids, tables)
    assert set(tables) == set(TABLES)
    out = path.parent/"out"
    out.mkdir()
    for name in TABLES:
        output(out, name, tables[name])
    np.savez(out/"alarms.npz", ids=ids, methods=np.array(METHODS), alarms=np.column_stack(list(seen.values())),
             rules=np.array(list(RULES)), levels=np.column_stack(list(levels.values())))
    p.write(out/"summary.json", dict(rows={k: len(v) for k, v in tables.items()}, controls=checked,
        alarm_columns_verified=3, images=len(ids), seed=p.SEED, resamples=p.REPS, methods=list(METHODS),
        potential_both=passed, parents=state["receipts"], samples=state["samples"]))


def export(tag="D121"):
    from reference_tables import Export
    from review_tables import subset
    obj = Export(tag)
    obj.source(tag, "summary.json")
    for key in ("quality", "pairs", "omitted", "cuts", "admission", "work"):
        subset(obj, tag, key)
    for key in ("cost", "increment"):
        subset(obj, tag, key, lambda r: r["product"] == "*")
    obj.end()


if __name__ == "__main__":
    if sys.argv[1] == "export":
        with st.lock("timing", shared=True):
            export(*sys.argv[2:])
    else:
        main(Path(sys.argv[1]))
