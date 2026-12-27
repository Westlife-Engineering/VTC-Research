"""Role-preserving, iterator-only scoring on a single caller-locked split.

paired.py owns statistical kernels. The caller controls provenance, permissions,
locks, and publication. No file access here except writing to the given cases sink.
"""
from collections import Counter, defaultdict
import math

import numpy as np

import paired as p
from paired import check


def _rows(source):
    for row in source:
        check(isinstance(row, dict), "expected raw row dictionary")
        yield row


def _manifests(split, evaluation, calibration):
    ids, groups, images = {}, {}, set()
    products = {split: set(), "calibration": set()}
    for role, rows in ((split, evaluation), ("calibration", calibration)):
        for row in _rows(rows):
            p.identifiers(row)
            i, g = row["id"], row["group_id"]
            check(row["role"] == role and (role == split or row["label"] == 0),
                  f"wrong split or calibration label {i}")
            check(i not in ids and row["image"] not in images, f"duplicate ID/image {i}")
            key = role, p.product(row)
            check(groups.setdefault(g, key) == key, f"group leakage {g}")
            for old, new in (("gold", "label"), ("micro", "tiny"), ("category", "product")):
                if old in row:
                    value = bool(row[old]) if old == "micro" else row[old]
                    check(value == row[new], f"conflicting {old} {i}")
            ids[i] = row
            images.add(row["image"])
            products[role].add(key[1])
    check(products[split] and products[split] <= products["calibration"],
          "empty evaluation or missing calibration products")
    return ids


def _source(ids, row):
    i = row["id"]
    check(i in ids, f"unknown ID {i}")
    source = ids[i]
    check(row["role"] == source["role"], f"wrong role {i}")
    if "sha256" in source:
        check(row["sha256"] == source["sha256"], f"conflicting sha256 {i}")
    for field in ("label", "tiny", "group_id", "product", "dataset"):
        check(field not in row or row[field] == source[field], f"conflicting {field} {i}")
    return source


def _predict(split, ids, design, predictions):
    pred = {a: {} for a in design["arms"]}
    budgets, defects = design.get("budgets", {}).copy(), {}
    for row in _rows(predictions):
        source = _source(ids, row)
        i, a = row["id"], row["arm"]
        key = f"{a}/{i}"
        check(a in pred and i not in pred[a], f"unknown arm or duplicate {key}")
        score, branch, sel, h, t = (row[k] for k in ("score", "branch", "selected", "hit", "defect"))
        check(type(score) in (int, float) and math.isfinite(score)
              and isinstance(branch, str) and branch, f"bad score or branch {key}")
        check(isinstance(sel, list), f"missing selection {key}")
        k = len(sel)
        check(k in (0, 72, 192) and k == budgets.setdefault(a, k)
              and all(type(x) is int and 0 <= x < 576 for x in sel)
              and all(x < y for x, y in zip(sel, sel[1:])), f"bad selection {key}")
        if t is None or t == 0:
            check(h in (None, 0), f"hit without defect {key}")
            h = t = None
        else:
            check(source["label"] and type(t) is type(h) is int and 0 <= h <= t <= 576
                  and (h <= k and t-h <= 576-k if k else t == h), f"bad coverage {key}")
        if k:
            check(defects.setdefault(i, t) == t, f"inconsistent defect grids {key}")
        if source["role"] == split:
            pred[a][i] = (score, branch, h, t, sum(1 << x for x in sel) if k else None)
        else:
            pred[a][i] = score
    for a, rows in pred.items():
        check(ids.keys() == rows.keys(), f"{a} missing predictions")
        present = {rows[i][3] is not None for i, m in ids.items() if m["role"] == split and m["label"]}
        check(len(present) <= 1, f"{a} incomplete anomaly coverage")
    return pred, budgets


def _quality(split, ids, pred, d, cases):
    # Exactly one aggregation path, preserving the original role on every row.
    eval_rng, cal_rng = map(np.random.default_rng, np.random.SeedSequence(p.SEED).spawn(2))
    groups = p.bucket(sorted(ids.values(), key=lambda r: r["id"]), lambda r: (*p.product(r), r["role"]))
    products = p.bucket(sorted((ds, prod) for ds, prod, role in groups if role == split), lambda x: x[0])
    pairs = [tuple(pair) for pair in d["pairs"]]
    summary, details = defaultdict(list), dict(products=[], leave_product=[])
    distributions = []
    for ds, keys in products.items():
        parts = []
        for _, prod in keys:
            part = p.per_product(groups[ds, prod, split], groups[ds, prod, "calibration"],
                                 pred, pairs, eval_rng, cal_rng)
            parts.append(part)
            table, _values = p.quality_table([part], d, ds, prod)
            details["products"].append(dict(dataset=ds, product=prod, **table,
                thresholds={a: p.interval(v) for a, v in part["thresholds"].items()},
                strata={"+".join(k[-1]): len(gs) for k, gs in part["strata"].items()},
                calibration=part["calibration"], calibration_groups=len(part["cal_groups"]),
                branches=p.counterexamples(part, d, cases)))
        table, v = p.quality_table(parts, d, ds)
        for name, rows in table.items():
            summary[name].extend(rows)
        distributions.append(v)
        if len(parts) > 1:
            n = sum(part["counts"][0] for part in parts)
            den = sum(part["den"][0] for part in parts)
            for (_, prod), part in zip(keys, parts):
                rest = 100*p.divide(n-part["counts"][0], den-part["den"][0])
                for a, b in pairs:
                    delta = rest[d["arms"].index(a)] - rest[d["arms"].index(b)]
                    details["leave_product"].append(dict(dataset=ds, removed=prod, candidate=a,
                        reference=b, **{m: float(x) if np.isfinite(x) else None
                                        for m, x in zip(p.METRICS, delta)}))
    if len(distributions) == 2:
        mean = sum(distributions)/2
        for a, b in pairs:
            delta = mean[:, d["arms"].index(a)] - mean[:, d["arms"].index(b)]
            summary["pairs"].append(dict(dataset="equal", candidate=a, reference=b, **p.intervals(delta)))
        for name, effect, v in p.effects(d, mean):
            summary["effects"].append(dict(dataset="equal", factorial=name, effect=effect, **p.intervals(v)))
    return summary, details


def _clock_data(split, ids, d, samples, timings):
    rows = list(_rows(samples))
    matched = {r["id"] for r in rows}
    check(rows and len(matched) == len(rows), "duplicate/empty timing manifest")
    for row in rows:
        p.identifiers(row)
        src = _source(ids, row)
        check(row["role"] == split and row["image"] == src["image"], "timing ID mismatch")
    check(max(Counter(r["dataset"] for r in rows).values()) <= 100, "timing pool exceeds 100 per dataset")
    groups = {r["group_id"] for r in rows}
    check(all(i in matched or r["group_id"] not in groups for i, r in ids.items()), "split timing group")
    seq, data, resident, prev = {}, {}, {}, None
    for row in _rows(timings):
        _source(ids, row)
        i, a, j = row["id"], row["arm"], row["pass_id"]
        check(i in matched and a in d["arms"] and type(j) is int and j in (0, 1), "unknown timing row")
        ms, peak, bank, live = (row[k] for k in ("ms", "peak_bytes", "bank_bytes", "all_products_bytes"))
        check(type(ms) in (float, int) and math.isfinite(ms) and ms > 0
              and all(type(n) is int and n >= 0 for n in (peak, bank, live)), "invalid timing fields")
        check(bank <= live == resident.setdefault(a, live), "resident byte drift")
        key = j, i
        if key != prev:
            check(key not in seq, "arms not consecutive per image and pass")
            check(not j or (0, i) in seq, "reverse pass before forward pass")
            seq[key], prev = [], key
        check(a not in seq[key], "duplicate timing arm")
        seq[key].append(a)
        data[i, j, a] = ms, peak, bank, live
    check(set(seq) == {(j, i) for i in matched for j in (0, 1)}, "missing pass or ID")
    arms = sorted(next(iter(seq.values())))
    check(sorted(d.get("timed_arms", arms)) == arms, "wrong timing arm set")
    for i in matched:
        check(sorted(seq[0, i]) == arms and seq[0, i] == seq[1, i][::-1], "missing/reversed order error")
    return sorted(rows, key=lambda r: r["id"]), arms, data


def _latency(split, ids, d, samples, timings):
    rows, arms, data = _clock_data(split, ids, d, samples, timings)
    rng = np.random.default_rng(p.SEED)
    timed, ratios, pools = [], [], []
    strata = p.bucket(rows, lambda r: r["dataset"])
    for ds in sorted(strata):
        part = strata[ds]
        w, _, _ = p.weights(part, rng, timing=True)
        pools.append((ds, part, w))
    if len(pools) == 2:
        # Each deletion touches one group; hold the other library fixed.
        x, y = (pool[2] for pool in pools)
        base = p.BASE
        mix = np.concatenate([np.hstack([x[:base], y[:base]]),
                              np.hstack([x[base:], np.repeat(y[:1], len(x)-base, 0)]),
                              np.hstack([np.repeat(x[:1], len(y)-base, 0), y[base:]])])
        pools.append(("mixed", pools[0][1] + pools[1][1], mix))
    for ds, part, w in pools:
        q = {}
        for arm in arms:
            records = [data[r["id"], j, arm] for r in part for j in (0, 1)]
            ms, peak, bank, live = zip(*records)
            ms = np.array(ms, float)
            q[arm] = p.quantiles(ms, w)
            tail = {r["group_id"] for r, pair in zip(part, ms.reshape(-1, 2))
                    if np.max(pair) >= q[arm]["p95"][0]}
            timed.append(dict(dataset=ds, arm=arm, images=len(part), groups=len(w)-p.BASE,
                              p95_tail_groups=len(tail), observations=len(ms), peak_bytes=max(peak),
                              transfer_peak_bytes=max(bank), transfer_mean_bytes=sum(bank)/len(bank),
                              resident_bytes=live[0], **{k: p.interval(v) for k, v in q[arm].items()}))
        for a, b in d["pairs"]:
            if a not in q or b not in q:
                continue
            ratio = {k: v/q[b][k] for k, v in q[a].items()}
            ratios.append(dict(dataset=ds, candidate=a, reference=b,
                **{k: p.interval(v) for k, v in ratio.items()},
                delete_unstable={k: [cut for cut in (.90, .95, 1.05)
                                     if np.any(~np.isfinite(v[p.BASE:])) or
                                     np.any((v[p.BASE:] <= cut) != (v[0] <= cut))]
                                 for k, v in ratio.items()}))
    return timed, ratios


def compute(split, design, evaluation, calibration, predictions, clock_samples, timings, cases):
    """Score one split of authenticated dictionary iterators, preserving its identity.

    Pass both clock arguments as None for quality-only regression. cases is a
    writable text sink controlled by the caller. Never silently skip input arms.
    """
    check(type(split) is str and split in ("A", "B"), "explicit split A or B required")
    check((clock_samples is None) == (timings is None), "supply both clock inputs together")
    check(callable(getattr(cases, "write", None)), "expected cases text sink")
    check((p.SEED, p.REPS, p.BASE) == (42, 2000, 2001), "unexpected paired protocol")
    try:
        p.design(design)
        ids = _manifests(split, evaluation, calibration)
        pred, budgets = _predict(split, ids, design, predictions)
        timed, ratios = (_latency(split, ids, design, clock_samples, timings)
                         if timings is not None else ([], []))
        summary, details = _quality(split, ids, pred, design, cases)
    except KeyError as error:
        raise ValueError(f"missing field {error}") from error
    summary.update(timing=timed, ratios=ratios, seed=p.SEED, resamples=p.REPS, split=split,
                   design=design, selected_counts=budgets, ignored_prediction_rows={})
    return summary, details
