"""E003 paired inference on development A. See STATS.md for estimands and input contracts."""
import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SEED, REPS = 42, 2000
BASE = REPS + 1  # row zero always represents the original sample
LIMIT = {"tiny_recall": -2, "recall": -2, "fpr": 1}
METRICS = [*LIMIT, "macro_auroc", "tiny_any", "tiny_all", "any", "all"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def records(paths):
    for path in paths:
        with open(path) as f:
            for i, line in enumerate(f, 1):
                row = json.loads(line)
                check(isinstance(row, dict), f"{path}:{i} expected object")
                yield row


def bucket(rows, key):
    result = defaultdict(list)
    for row in rows:
        result[key(row)].append(row)
    return result


def product(row):
    return row["dataset"], row["product"]


def label(row):
    return "normal" if not row["label"] else "tiny" if row["tiny"] else "other"


def identifiers(row):
    for key in ("id", "dataset", "product", "group_id"):
        check(isinstance(row[key], str) and row[key], f"bad {key}")
    check(type(row["label"]) is int and row["label"] in (0, 1)
          and type(row["tiny"]) is bool and (row["label"] or not row["tiny"]), "bad label")


def manifests(evaluation, calibration):
    ids, groups, images = {}, {}, set()
    for path, role in ((evaluation, "A"), (calibration, "calibration")):
        for row in records([path]):
            identifiers(row)
            i, g = row["id"], row["group_id"]
            check(row["role"] == role and (role == "A" or row["label"] == 0), f"wrong split {i}")
            check(i not in ids and row["image"] not in images, f"duplicate ID/image {i}")
            check(groups.setdefault(g, (role, product(row))) == (role, product(row)), f"group leakage {g}")
            ids[i] = row
            images.add(row["image"])
    for key in ("gold", "micro", "category"):
        target = {"gold": "label", "micro": "tiny", "category": "product"}[key]
        check(all(key not in r or (bool(r[key]) if key == "micro" else r[key]) == r[target]
                  for r in ids.values()), f"inconsistent {key}")
    a = {product(r) for r in ids.values() if r["role"] == "A"}
    c = {product(r) for r in ids.values() if r["role"] == "calibration"}
    check(a and a <= c, f"empty A or missing calibration products {a-c}")
    return ids


def design(d):
    arms = d["arms"]
    check(arms and isinstance(arms, list) and len(arms) == len(set(arms))
          and all(type(a) is str and a for a in arms), "bad arms")
    pairs = d["pairs"]
    check(isinstance(pairs, list) and all(isinstance(p, list) and len(p) == 2 and len(set(p)) == 2 and set(p) <= set(arms) for p in pairs)
          and len({tuple(p) for p in pairs}) == len(pairs), "invalid pairs")
    check(set(d.get("budgets", {})) <= set(arms), "unknown arm budget")
    for cells in d.get("factorials", {}).values():
        check(isinstance(cells, list) and len(cells) == len(set(cells)) == 4 and set(cells) <= set(arms), "invalid factorial")


def predictions(ids, d, paths, allow_extra):
    # Store exact selected sets only for A. Calibration needs only the score.
    pred = {a: {} for a in d["arms"]}
    budgets, ignored, defects = d.get("budgets", {}).copy(), Counter(), {}
    for r in records(paths):
        i, a = r["id"], r["arm"]
        check(i in ids, f"unknown prediction ID {i}")
        if a not in pred and allow_extra:
            ignored[a] += 1
            continue
        key = f"{a}/{i}"
        check(a in pred and i not in pred[a], f"unknown arm or duplicate {key}")
        m = ids[i]
        for field in ("label", "tiny", "group_id", "product", "dataset", "role"):
            check(field not in r or r[field] == m[field], f"conflicting {field} {key}")
        s, branch, sel, h, t = (r[k] for k in ("score", "branch", "selected", "hit", "defect"))
        check(type(s) in (int, float) and math.isfinite(s)
              and isinstance(branch, str) and branch, f"bad score or branch {key}")
        k = len(sel)
        check(isinstance(sel, list) and k in (0, 72, 192) and k == budgets.setdefault(a, k)
              and (not k or (0 <= sel[0] and sel[-1] < 576 and all(type(x) is int for x in sel)
                             and all(x < y for x, y in zip(sel, sel[1:])))), f"bad selection {key}")
        if t is None or t == 0:
            check(h in (None, 0), f"hit without defect {key}")
            t = h = None
        else:
            check(m["label"] and type(t) is type(h) is int and 0 <= h <= t <= 576
                  and (h <= k and t-h <= 576-k if k else t == h), f"bad coverage {key}")
        if k:
            check(defects.setdefault(i, t) == t, f"inconsistent defect grids {key}")
        if m["role"] == "A":
            pred[a][i] = (s, branch, h, t, sum(1 << x for x in sel) if sel else None)
        else:
            pred[a][i] = s
    for a, rows in pred.items():
        missing = ids.keys() - rows.keys()
        check(not missing, f"{a} missing {len(missing)} IDs incl. {sorted(missing)[:3]}")
        available = {rows[i][3] is not None for i, m in ids.items() if m["role"] == "A" and m["label"]}
        check(len(available) <= 1, f"{a} incomplete anomaly coverage (different denominators)")
    return pred, budgets, ignored


def grouped(rows, timing=False):
    groups = bucket(range(len(rows)), lambda i: rows[i]["group_id"])
    strata = defaultdict(list)
    for g in sorted(groups):
        members = [rows[i] for i in groups[g]]
        labels = {r["label"] if timing else label(r) for r in members}
        strata[(*product(members[0]), tuple(sorted(labels)))].append(g)
    return groups, strata


def weights(rows, rng, timing=False):
    """Integer image multiplicities, with equal counts within each group."""
    groups, strata = grouped(rows, timing)
    w = np.ones((BASE + len(groups), len(rows)), dtype=np.int32)
    for j, g in enumerate(sorted(groups)):
        w[BASE+j, groups[g]] = 0
    for key in sorted(strata):
        gs = strata[key]
        n = len(gs)
        if n == 1:
            continue
        draw = rng.integers(n, size=(REPS, n)) + n*np.arange(REPS)[:, None]
        counts = np.bincount(draw.ravel(), minlength=REPS*n).reshape(REPS, n)
        for j, g in enumerate(gs):
            w[1:BASE, groups[g]] = counts[:, j, None]
    return w, groups, strata


def thresholds(s, w):
    order = s.argsort()
    cumulative = w[:, order].cumsum(axis=1, dtype=np.int32)
    n = cumulative[:, -1]
    rank = n - n//20
    out = s[order][(cumulative >= rank[:, None]).argmax(1)]
    return np.where(n > 0, out, np.nan)


def auc(s, y, w):
    """Weighted positive-vs-negative wins plus half ties, no pair matrix."""
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    neg = neg[s[neg].argsort()]
    lower = np.searchsorted(s[neg], s[pos], "left")
    upper = np.searchsorted(s[neg], s[pos], "right")
    c = np.zeros((len(w), 1 + len(neg)), np.int32)
    np.cumsum(w[:, neg], axis=1, out=c[:, 1:])
    twice = ((c[:, lower] + c[:, upper])*w[:, pos]).sum(1)
    count = c[:, -1]*w[:, pos].sum(1)
    return divide(twice, 2*count), count > 0


def divide(n, d):
    return np.divide(n, d, where=d > 0, out=np.full_like(n, np.nan, dtype=float))


def interval(v):
    ok = v[1:BASE]
    ok = ok[np.isfinite(ok)]
    lo, hi = np.percentile(ok, [2.5, 97.5]) if len(ok) else (None, None)
    return dict(point=float(v[0]) if np.isfinite(v[0]) else None, lo=lo, hi=hi, valid=len(ok))


def combine(items):
    # A pooled leave-one replicate differs from the pooled point in just one product.
    items = list(items)
    base = sum(z[:BASE] for z in items)
    return np.concatenate([base, *(base[0] + (z[BASE:] - z[0]) for z in items)])


def per_product(rows, cal, pred, pairs, rng_eval, rng_cal):
    w, groups, strata = weights(rows, rng_eval)
    wc, cg, _ = weights(cal, rng_cal)
    # Append delete-one-calibration-group rows, keeping the evaluation pool intact.
    w = np.concatenate([w, np.broadcast_to(w[0], (len(cg), len(rows)))])
    y = np.array([r["label"] for r in rows], bool)
    tiny = np.array([r["tiny"] for r in rows])
    masks = [tiny, y, ~y]
    scores, th, point, hit, branches, selected = {}, {}, {}, {}, {}, {}
    n = np.zeros((len(w), len(pred) + len(pairs), len(METRICS)))
    den = np.zeros_like(n)
    for j, (arm, p) in enumerate(pred.items()):
        vals = [p[r["id"]] for r in rows]
        scores[arm] = np.array([v[0] for v in vals], float)
        branches[arm] = [v[1] for v in vals]
        selected[arm] = [v[4] for v in vals]
        h, t = np.array([v[2:4] for v in vals], float).T
        hit[arm] = h, t
        raw = thresholds(np.array([p[r["id"]] for r in cal], float), wc)
        th[arm] = np.concatenate([raw[:BASE], np.repeat(raw[0], len(groups)), raw[BASE:]])
        au, eligible = auc(scores[arm], y, w)
        n[:, j, 3], den[:, j, 3] = np.nan_to_num(au), eligible
        for z, mask in enumerate((tiny, y)):
            covered = w[:, mask & (t > 0)]
            for k, event in enumerate((h > 0, h == t)):
                idx = 4+2*z+k
                n[:, j, idx] = w[:, mask & event].sum(1)
                den[:, j, idx] = covered.sum(1)
    keys = [(a, a) for a in pred] + pairs
    for j, (arm, ref) in enumerate(keys):
        alarms = scores[arm] > th[ref][:, None]
        point[arm, ref] = alarms[0]
        for k, mask in enumerate(masks):
            n[:, j, k] = (w[:, mask]*alarms[:, mask]).sum(1)
            n[~np.isfinite(th[ref]), j, k] = np.nan
            den[:, j, k] = w[:, mask].sum(1)
    return dict(rows=rows, groups=groups, strata=strata, calibration=len(cal), cal_groups=cg,
                thresholds=th, scores=scores, alarms=point, hit=hit, branches=branches,
                selected=selected, counts=n, den=den, masks=masks)


def endpoint_support(rows, mask):
    count = Counter(r["group_id"] for r, keep in zip(rows, mask) if keep)
    total = sum(count.values())
    return dict(images=total, groups=len(count), step_pp=100/total if total else None,
                largest_group_pp=100*max(count.values())/total if total else None)


def guard(v, name, changed, support):
    threshold = LIMIT[name]
    low_bad = threshold < 0
    ok = lambda x: x >= threshold-1e-10 if low_bad else x <= threshold+1e-10
    sensitivity = v[BASE:]
    finite = sensitivity[np.isfinite(sensitivity)]
    info = interval(v)
    flags = []
    if not support["images"]:
        flags.append("absent")
    elif support["step_pp"] > abs(threshold):
        flags.append("coarse")
    if changed < 2:
        flags.append("few_changed_groups")
    if info["valid"] < REPS or info["lo"] == info["hi"]:
        flags.append("degenerate_or_incomplete_ci")
    if len(finite) < len(sensitivity) or np.any(ok(finite) != ok(v[0])):
        flags.append("delete_group_unstable")
    return dict(changed_groups=changed, point_pass=bool(ok(v[0])) if support["images"] else None,
                ci_pass=bool(ok(info["lo" if low_bad else "hi"])) if info["valid"] else None,
                delete_min=float(finite.min()) if len(finite) else None,
                delete_max=float(finite.max()) if len(finite) else None, flags=flags)


def intervals(values):
    return {metric: interval(v) for metric, v in zip(METRICS, values.T)}


def effects(d, values):
    arms = d["arms"]
    for name, cells in d.get("factorials", {}).items():
        a, b, c, e = (values[:, arms.index(key)] for key in cells)
        yield name, "first", ((b-a)+(e-c))/2
        yield name, "second", ((c-a)+(e-b))/2
        yield name, "interaction", (e-c)-(b-a)


def counterexamples(p, d, cases):
    """Branch tables and raw example IDs stay on the execution host."""
    counts = defaultdict(Counter)
    for i, r in enumerate(p["rows"]):
        for a, b in d["pairs"]:
            ca, cb = (bool(p["alarms"][u, u][i]) for u in (a, b))
            ba, bb = (p["branches"][u][i] for u in (a, b))
            sa, sb = (p["selected"][u][i] for u in (a, b))
            ha, ta = (x[i] for x in p["hit"][a])
            hb, tb = (x[i] for x in p["hit"][b])
            event = dict(rescue=ca != cb and ca == r["label"], loss=ca != cb and cb == r["label"],
                         branch_flip=ba != bb, alarm=ca, ref_alarm=cb,
                         all_missed=ha == ta and not ca, ref_all_missed=hb == tb and not cb,
                         gained_all=ha == ta and hb < tb, lost_all=ha < ta and hb == tb,
                         all_gain_loss=ha == ta and hb < tb and cb and not ca)
            if sa is not None and sb is not None:
                event.update(selection_change=sa != sb, displaced=(sb & ~sa).bit_count(),
                             added=(sa & ~sb).bit_count(), comparable_selection=1)
            key = (a, b, label(r), ba, bb)
            counts[key].update({"images": 1, **{k: int(v) for k, v in event.items()}})
            if (ca != cb or ba != bb or event["all_missed"] or event["lost_all"] or event["gained_all"]
                    or (ca and not r["label"])):
                cases.write(json.dumps(dict(id=r["id"], candidate=a, reference=b, size=label(r),
                                            branch=ba, ref_branch=bb, **{k: int(v) for k, v in event.items()}),
                                       ensure_ascii=False) + "\n")
    return [dict(candidate=a, reference=b, size=size, branch=ba, ref_branch=bb, **v)
            for (a, b, size, ba, bb), v in counts.items()]


def quality_table(parts, d, dataset, product_name=None):
    rows = [r for p in parts for r in p["rows"]]
    counts = combine(p["counts"] for p in parts)
    den = combine(p["den"] for p in parts)
    values = 100*divide(counts, den)
    meta = dict(dataset=dataset)
    if product_name is not None:
        meta["product"] = product_name
    support = {name: endpoint_support(rows, np.concatenate([p["masks"][k] for p in parts]))
               for k, name in enumerate(LIMIT)}
    out = dict(quality=[], pairs=[], effects=[])
    arms = d["arms"]
    for j, a in enumerate(arms):
        out["quality"].append(dict(**meta, arm=a, **intervals(values[:, j]),
                                   numerator=dict(zip(METRICS, counts[0, j].tolist())),
                                   denominator=dict(zip(METRICS, den[0, j].astype(int).tolist()))))
    for j, (a, b) in enumerate(d["pairs"]):
        delta = values[:, arms.index(a)] - values[:, arms.index(b)]
        fixed = values[:, len(arms)+j] - values[:, arms.index(b)]
        guards, transitions = {}, {}
        for k, name in enumerate(LIMIT):
            changed, n_up, n_down = set(), 0, 0
            for p in parts:
                mask = p["masks"][k]
                ca, cb = (p["alarms"][u, u] for u in (a, b))
                n_up += int(np.sum(mask & ca & ~cb))
                n_down += int(np.sum(mask & cb & ~ca))
                changed.update(p["rows"][l]["group_id"] for l in np.flatnonzero(mask & (ca != cb)))
            guards[name] = guard(delta[:, k], name, len(changed), support[name])
            rescued, lost = (n_down, n_up) if name == "fpr" else (n_up, n_down)
            transitions[name] = dict(rescued=rescued, lost=lost, n=support[name]["images"])
        out["pairs"].append(dict(**meta, candidate=a, reference=b, **intervals(delta),
                                 fixed_threshold={name: interval(fixed[:, k]) for k, name in enumerate(LIMIT)},
                                 transitions=transitions, guard=guards))
    for name, effect, v in effects(d, values):
        out["effects"].append(dict(**meta, factorial=name, effect=effect, **intervals(v)))
    out["support"] = [dict(**meta, **support)]
    return out, values[:BASE].copy()


def quality(ids, pred, d, cases):
    evaluation, calibration = np.random.SeedSequence(SEED).spawn(2)
    rng_eval, rng_cal = np.random.default_rng(evaluation), np.random.default_rng(calibration)
    groups = bucket(sorted(ids.values(), key=lambda r: r["id"]), lambda r: (*product(r), r["role"]))
    details = dict(products=[], leave_product=[])
    summary = defaultdict(list)
    distributions = []
    for ds in sorted({dataset for dataset, prod, role in groups if role == "A"}):
        parts, names = [], []
        for dataset, prod, role in sorted(groups):
            if ds != dataset or role != "A":
                continue
            names.append(prod)
            p = per_product(groups[ds, prod, role], groups[ds, prod, "calibration"], pred,
                            [tuple(pair) for pair in d["pairs"]], rng_eval, rng_cal)
            parts.append(p)
            table, _ = quality_table([p], d, ds, prod)
            details["products"].append(dict(dataset=ds, product=prod, **table,
                thresholds={a: interval(v) for a, v in p["thresholds"].items()},
                strata={"+".join(key[-1]): len(val) for key, val in p["strata"].items()},
                calibration=p["calibration"], calibration_groups=len(p["cal_groups"]),
                branches=counterexamples(p, d, cases)))
        table, v = quality_table(parts, d, ds)
        distributions.append(v)
        for key, entries in table.items():
            summary[key].extend(entries)
        if len(parts) > 1:
            n = sum(p["counts"][0] for p in parts)
            den = sum(p["den"][0] for p in parts)
            for name, p in zip(names, parts):
                remaining = 100*divide(n-p["counts"][0], den-p["den"][0])
                for a, b in d["pairs"]:
                    delta = remaining[d["arms"].index(a)] - remaining[d["arms"].index(b)]
                    details["leave_product"].append(dict(dataset=ds, removed=name, candidate=a,
                        reference=b, **{m: float(x) if np.isfinite(x) else None
                                        for m, x in zip(METRICS, delta)}))
    if len(distributions) == 2:
        mean = sum(distributions)/2
        for a, b in d["pairs"]:
            delta = mean[:, d["arms"].index(a)] - mean[:, d["arms"].index(b)]
            summary["pairs"].append(dict(dataset="equal", candidate=a, reference=b, **intervals(delta)))
        for name, effect, v in effects(d, mean):
            summary["effects"].append(dict(dataset="equal", factorial=name, effect=effect, **intervals(v)))
    return summary, details


def timing_data(ids, d, manifest, paths):
    rows = list(records([manifest]))
    matched = {r["id"] for r in rows}
    check(rows and len(matched) == len(rows), "duplicate/empty timing manifest")
    for row in rows:
        identifiers(row)
        r = ids[row["id"]]
        check(r["role"] == "A" and all(row[k] == r[k] for k in
              ("group_id", "image", "label", "tiny", "product", "dataset", "role")), "timing ID mismatch")
    check(max(Counter(r["dataset"] for r in rows).values()) <= 100, "timing pool exceeds 100 per dataset")
    gs = {r["group_id"] for r in rows}
    check(all(r["id"] in matched or r["group_id"] not in gs for r in ids.values()), "split timing group")
    seq, by_id, prev = {}, defaultdict(dict), None
    resident = {}
    for row in records(paths):
        i, a, j = row["id"], row["arm"], row["pass_id"]
        check(i in matched and a in d["arms"] and type(j) is int and j in (0, 1), "unknown timing row")
        check(type(row["ms"]) in (float, int) and math.isfinite(row["ms"]) and row["ms"] > 0
              and all(type(row[k]) is int and row[k] >= 0 for k in ("peak_bytes", "bank_bytes", "all_products_bytes")),
              "invalid timing fields")
        live = row["all_products_bytes"]
        check(0 <= row["bank_bytes"] <= live == resident.setdefault(a, live), "resident byte drift")
        key = j, i
        if prev != key:
            check(key not in seq, "arms not consecutive per image and pass")
            check(not j or (0, i) in seq, "reverse pass before forward pass")
            seq[key], prev = [], key
        check(a not in seq[key], "duplicate timing arm")
        seq[key].append(a)
        by_id[i][j, a] = row
    check(set(seq) == {(j, i) for i in matched for j in (0, 1)}, "missing pass or ID")
    arms = sorted(next(iter(seq.values())))
    check(sorted(d.get("timed_arms", arms)) == arms, "wrong timing arm set")
    for i in matched:
        check(sorted(seq[0, i]) == arms and seq[0, i] == seq[1, i][::-1], "missing/reversed order error")
    return sorted(rows, key=lambda r: r["id"]), arms, by_id


def quantiles(ms, w):
    # np.percentile(method='linear') on rows repeated by integer group multiplicity.
    # Both raw passes stay together. No averaging across passes before P95.
    order = ms.argsort()
    cumulative = w[:, order//2].cumsum(axis=1)
    sorted_ms = ms[order]
    n = cumulative[:, -1]
    result = {}
    for q in (50, 95):
        f = (n-1)*(q/100)
        near = (cumulative > np.floor(f)[:, None]).argmax(1)
        far = (cumulative > np.ceil(f)[:, None]).argmax(1)
        val = sorted_ms[near] + (f-np.floor(f))*(sorted_ms[far]-sorted_ms[near])
        result[f"p{q}"] = np.where(n > 0, val, np.nan)
    return result


def latency(ids, d, manifest, paths):
    rows, arms, data = timing_data(ids, d, manifest, paths)
    rng = np.random.default_rng(SEED)
    timed, ratios = [], []
    strata = bucket(rows, lambda r: r["dataset"])
    pools = []
    for ds in sorted(strata):
        part = strata[ds]
        w, groups, _ = weights(part, rng, timing=True)
        pools.append((ds, part, w))
    if len(pools) == 2:
        # The same resampled product groups feed each dataset and the fixed mixture.
        w1, w2 = (x[2] for x in pools)
        w = np.concatenate([np.hstack([w1[:BASE], w2[:BASE]]),
                            np.hstack([w1[BASE:], np.repeat(w2[:1], len(w1)-BASE, 0)]),
                            np.hstack([np.repeat(w1[:1], len(w2)-BASE, 0), w2[BASE:]])])
        pools.append(("mixed", pools[0][1]+pools[1][1], w))
    for ds, part, w in pools:
        q = {}
        for arm in arms:
            records_ = [data[r["id"]][j, arm] for r in part for j in (0, 1)]
            ms = np.array([r["ms"] for r in records_], float)
            q[arm] = quantiles(ms, w)
            tail_groups = {r["group_id"] for r, pair in zip(part, ms.reshape(-1, 2))
                           if np.max(pair) >= q[arm]["p95"][0]}
            timed.append(dict(dataset=ds, arm=arm, images=len(part), groups=len(w)-BASE,
                              p95_tail_groups=len(tail_groups),
                              observations=len(ms), peak_bytes=max(r["peak_bytes"] for r in records_),
                              transfer_peak_bytes=max(r["bank_bytes"] for r in records_),
                              transfer_mean_bytes=sum(r["bank_bytes"] for r in records_)/len(records_),
                              resident_bytes=records_[0]["all_products_bytes"],
                              **{k: interval(v) for k, v in q[arm].items()}))
        for a, b in d["pairs"]:
            if a not in q or b not in q:
                continue
            ratio = {k: v/q[b][k] for k, v in q[a].items()}
            ratios.append(dict(dataset=ds, candidate=a, reference=b, **{k: interval(v) for k, v in ratio.items()},
                delete_unstable={k: [limit for limit in (0.90, 0.95, 1.05)
                                     if np.any(~np.isfinite(v[BASE:])) or
                                     np.any((v[BASE:] <= limit) != (v[0] <= limit))]
                                 for k, v in ratio.items()}))
    return timed, ratios


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return dict(path=str(Path(path).resolve()), bytes=Path(path).stat().st_size, sha256=h.hexdigest())


def write(out, obj):
    with out.open("x") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        f.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("eval", "cal", "design", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--pred", type=Path, nargs="+", required=True)
    parser.add_argument("--allow-extra-arms", action="store_true")
    parser.add_argument("--timing", type=Path, nargs="+")
    parser.add_argument("--timing-manifest", type=Path)
    args = parser.parse_args(argv)
    check(bool(args.timing) == bool(args.timing_manifest), "supply timing and timing-manifest together")
    inputs = [args.design, args.eval, args.cal, *args.pred]
    if args.timing:
        inputs.extend([args.timing_manifest, *args.timing])
    evidence = [digest(path) for path in inputs]
    d = json.loads(args.design.read_text())
    design(d)
    ids = manifests(args.eval, args.cal)
    pred, budgets, ignored = predictions(ids, d, args.pred, args.allow_extra_arms)
    timed, ratios = latency(ids, d, args.timing_manifest, args.timing) if args.timing else ([], [])
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    with (out/"cases.jsonl").open("x") as f:
        summary, details = quality(ids, pred, d, f)
    summary.update(timing=timed, ratios=ratios, seed=SEED, resamples=REPS, split="A",
                   design=d, selected_counts=budgets, ignored_prediction_rows=ignored)
    check(evidence == [digest(path) for path in inputs], "inputs changed during scoring")
    write(out/"details.json", details)
    write(out/"summary.json", summary)
    write(out/"audit.json", dict(inputs=evidence, scorer=digest(__file__), argv=sys.argv if argv is None else argv,
                                 python=sys.version, numpy=np.__version__,
                                 outputs=[digest(out/f) for f in ("summary.json", "details.json", "cases.jsonl")]))
    print(json.dumps(dict(summary=str(out/"summary.json"), cases=str(out/"cases.jsonl"), rows=len(ids),
                          arms=d["arms"], ignored_arms=ignored, bootstrap=REPS)))


if __name__ == "__main__":
    main()

