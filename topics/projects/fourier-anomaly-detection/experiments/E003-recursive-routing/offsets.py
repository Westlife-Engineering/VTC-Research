"""R02 development-only matched-action offset diagnostic. See OFFSETS.md."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import paired as p
from paired import check, interval

ACTIONS = ("X_RO_2_FO", "X_RO_2_LR", "A5_side_3", "X_OO_8_FR", "X_OO_8_FO")
BRANCH = np.array(["L", "L", "B", "U", "U"])
P61, MERGER, LR = "P61-160510", "merger-only", ACTIONS[1]
ROUTERS = (P61, MERGER)
PAIRS = ((P61, MERGER), (P61, LR), (MERGER, LR))
VARIANTS = ("parent", "real", "offset_only", "debiased")
POLICIES = ("recalibrated", "fixed_parent")
ENDPOINTS = ("tiny_recall", "recall", "fpr")


def read_predictions(ids, paths):
    """Use only the seven matching 192-row arms from approved R01 worker shards."""
    seen = defaultdict(dict)
    ignored = Counter()
    for r in p.records(paths):
        sid, a = r["id"], r["arm"]
        check(sid in ids, f"unlisted id {sid}")
        if a not in ACTIONS + ROUTERS:
            ignored[a] += 1
            continue
        m = ids[sid]
        check(a not in seen[sid] and r["sha256"] == m["sha256"] and r["role"] == m["role"],
              f"duplicate or mismatched row {sid} {a}")
        k = ACTIONS.index(r["action"])
        if a in ROUTERS:
            check(r["branch"] == BRANCH[k], f"branch mismatch {sid} {a}")
        else:
            check(a == r["action"], f"wrong forced action {sid} {a}")
        order, selected = r["order"], r["selected"]
        check(r["k"] == len(order) == len(selected) == 192 and r["n"] == 576 and r["grid"] == [24, 24]
              and selected == sorted(set(order)) and 0 <= selected[0] <= selected[-1] < 576
              and all(type(i) is int for i in order), f"bad budget/order {sid} {a}")
        check(math.isfinite(r["score"]) and r["score"] == r["yes"] - r["no"], f"bad score {sid} {a}")
        signature = tuple(r[name] for name in ("ids_hash", "mask_hash", "position_hash_full", "visual_hash"))
        fingerprint = (r["score"], r["yes"], r["no"], r["position_hash"],
                       hashlib.sha256(np.asarray(order, dtype="<u2").tobytes()).digest(),
                       r["hit"], r["defect"])
        seen[sid][a] = (k, signature, fingerprint)
    output = {}
    for sid in ids:
        data = seen[sid]
        check(set(data) == set(ACTIONS + ROUTERS), f"incomplete arms {sid}")
        check(len({x[1] for x in data.values()}) == 1, f"inputs differ {sid}")
        for a in ROUTERS:
            check(data[a] == data[ACTIONS[data[a][0]]], f"forced-action mismatch {sid} {a}")
        output[sid] = ([data[a][2][0] for a in ACTIONS], [data[a][0] for a in (*ROUTERS, LR)])
    return output, ignored


def matrices(rows, predictions):
    scores, routes = zip(*(predictions[row["id"]] for row in rows))
    return np.asarray(scores, float), np.asarray(routes, int)


def fit(cal_scores, group_ids, wc):
    """Per-image paired differences of all potential actions, weighted by group draws."""
    n = len(ACTIONS)
    diffs = (cal_scores[:, :, None] - cal_scores[:, None, :]).reshape(-1, n*n)
    _, inverse, counts = np.unique(group_ids, return_inverse=True, return_counts=True)
    check(len(counts) >= 2, "at least two calibration groups required per product")
    group_sum = np.zeros((len(counts), n*n))
    np.add.at(group_sum, inverse, diffs)
    sums = wc @ diffs
    totals = wc.sum(axis=1)
    check(np.all(totals > 0), "empty calibration draw")
    return sums, totals, group_sum[inverse], counts[inverse]


def crossfit(fit_data, wc, indices):
    """Remove *all* copies of each original calibration group from its own prediction."""
    sums, totals, grouped, sizes = fit_data
    numerator = sums[:, indices] - wc*grouped[np.arange(wc.shape[1]), indices]
    denominator = totals[:, None] - wc*sizes
    return p.divide(numerator, denominator)


def row_quantiles(scores, wc):
    """A distinct set of normal scores in every bootstrap draw."""
    ok = (~np.any((wc > 0) & ~np.isfinite(scores), axis=1))
    order = np.argsort(scores, axis=1)
    cumulative = np.take_along_axis(wc, order, axis=1).cumsum(axis=1, dtype=np.int32)
    count = cumulative[:, -1:]
    at = (cumulative >= count - count//20).argmax(axis=1)
    row = np.arange(len(at))
    return np.where(ok, scores[row, order[row, at]], np.nan)


def infer(x, cal, fit_data, wc, pair):
    """Rows correspond to point estimate and then bootstrap replicates."""
    a, b = [(*ROUTERS, LR).index(k) for k in pair]
    scores, routes = x
    cs, cr = cal
    src, dst = routes[:, b], routes[:, a]
    csrc, cdst = cr[:, b], cr[:, a]
    i, j = np.arange(len(scores)), np.arange(len(cs))
    parent, real = scores[i, src], scores[i, dst]
    c_parent, c_real = cs[j, csrc], cs[j, cdst]
    sums, totals = fit_data[:2]
    offset = sums[:, dst*len(ACTIONS)+src]/totals[:, None]
    cal_offset = crossfit(fit_data, wc, cdst*len(ACTIONS)+csrc)
    cuts = np.stack([p.thresholds(c_parent, wc), p.thresholds(c_real, wc),
                     row_quantiles(c_parent+cal_offset, wc),
                     row_quantiles(c_real-cal_offset, wc)])
    cuts = np.stack([cuts, np.broadcast_to(cuts[0], cuts.shape)])
    scores = (parent, real, parent+offset, real-offset)
    calls = np.stack([s > cuts[:, k, :, None] for k, s in enumerate(scores)], axis=1)
    return dict(calls=calls, cuts=cuts, src=src, dst=dst, parent=parent, real=real, offset=offset[0])


def counts(rows, w, result):
    y = np.array([r["label"] for r in rows], bool)
    masks = [np.array([r["tiny"] for r in rows]), y, ~y]
    src, dst = result["src"], result["dst"]
    switched = src != dst
    changed = BRANCH[src] != BRANCH[dst]
    support, stats = {}, {}
    for name, mask in zip(ENDPOINTS, masks):
        support[name] = p.endpoint_support(rows, mask)
        sub = w[:, mask]
        hits = (result["calls"][:, :, :, mask]*sub).sum(axis=-1, dtype=float)
        if mask.any():
            hits[~np.isfinite(result["cuts"])] = np.nan
        stats[name] = dict(hits=hits, n=sub.sum(axis=1), actions=w[:, mask & switched].sum(axis=1),
                           branches=w[:, mask & changed].sum(axis=1))
    return support, stats


def transitions(rows, result):
    """Count both directions and overlap on the same A images at the point estimate."""
    result_rows = defaultdict(Counter)
    for i, r in enumerate(rows):
        for t, policy in enumerate(POLICIES):
            parent, real, offset, residual = result["calls"][t, :, 0, i]
            for key in (("tiny_recall", "recall") if r["tiny"] else
                        ("recall",) if r["label"] else ("fpr",)):
                for j, alt in enumerate((real, offset, residual), 1):
                    dest = result_rows[policy, VARIANTS[j], key]
                    dest.update(images=1, parent_alarms=int(parent), alarms=int(alt),
                                rescued=int(parent != alt and alt == r["label"]),
                                lost=int(parent != alt and alt != r["label"]),
                                reproduced_rescue=int(real != parent and real == alt and real == r["label"]),
                                reproduced_loss=int(real != parent and real == alt and real != r["label"]),
                                new_changes=int(real == parent and parent != alt),
                                changed_without_switch=int(result["src"][i] == result["dst"][i] and parent != alt))
    return result_rows


def summarize(parts, pair, ds, prod=None):
    meta = dict(dataset=ds, candidate=pair[0], reference=pair[1])
    if prod is not None:
        meta["product"] = prod
    totals, transitions_all = {}, defaultdict(Counter)
    for stats, moves in parts:
        for k, row in moves.items():
            transitions_all[k].update(row)
    for key in ENDPOINTS:
        totals[key] = {name: sum(stats[key][name] for stats, _ in parts)
                       for name in ("hits", "n", "actions", "branches")}
    comparisons = []
    for t, policy in enumerate(POLICIES):
        for v, name in enumerate(VARIANTS[1:], 1):
            row = dict(**meta, threshold=policy, variant=name, transitions={}, gap_to_real={})
            for key, values in totals.items():
                hits, n = values["hits"][t], values["n"]
                row[key] = interval(100*p.divide(hits[v]-hits[0], n))
                row["gap_to_real"][key] = interval(100*p.divide(hits[v]-hits[1], n))
                row["transitions"][key] = dict(transitions_all[policy, name, key]) or dict(images=0)
            comparisons.append(row)
    switches = dict(**meta)
    for key, values in totals.items():
        switches[key] = dict(n=int(values["n"][0]))
        for change in ("actions", "branches"):
            if change == "branches" and pair[1] == LR:
                continue
            switches[key][change] = dict(count=int(values[change][0]),
                                         **interval(100*p.divide(values[change], values["n"])))
    return comparisons, switches


def examples(rows, pair, z, cases, best):
    """Opposing cases are chosen within label and direction, not by outcome alone."""
    paths = defaultdict(Counter)
    for i, r in enumerate(rows):
        a, b = ACTIONS[z["dst"][i]], ACTIONS[z["src"][i]]
        parent, real, delta = (float(z[k][i]) for k in ("parent", "real", "offset"))
        residual = real-parent-delta
        for t, policy in enumerate(POLICIES):
            calls = [int(v) for v in z["calls"][t, :, 0, i]]
            h0, hr, ho, hd = calls
            key = (policy, p.label(r), a, b)
            paths[key].update(images=1, observed_gap=real-parent, residual_gap=residual,
                              real_rescue=int(hr != h0 and hr == r["label"]),
                              real_loss=int(hr != h0 and hr != r["label"]),
                              offset_matches_change=int(hr != h0 and ho == hr),
                              debiased_matches_change=int(hr != h0 and hd == hr),
                              offset_only_change=int(h0 == hr and h0 != ho))
            if a == b and len(set(calls)) == 1:
                continue
            record = dict(id=r["id"], group_id=r["group_id"], dataset=r["dataset"], product=r["product"],
                          candidate=pair[0], reference=pair[1], size=p.label(r), threshold=policy,
                          source=b, target=a, parent=parent, real=real, offset_only=parent+delta,
                          debiased=real-delta, normal_gap=delta, residual_gap=residual,
                          cuts=dict(zip(VARIANTS, z["cuts"][t, :, 0].tolist())),
                          alarms=dict(zip(VARIANTS, calls)))
            cases.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+"\n")
            if a != b and hr != h0:
                outcome = "rescue" if hr == r["label"] else "loss"
                label = "reproduced" if ho == hr else "not_reproduced"
                category = (r["dataset"], pair, policy, p.label(r), outcome, label)
                rank = (-abs(residual), r["id"])
                if category not in best or rank < best[category][0]:
                    best[category] = (rank, dict(**record, outcome=outcome, offset_match=label))
    table = []
    for (t, size, a, b), values in paths.items():
        for key in ("observed_gap", "residual_gap"):
            values[key] /= values["images"]
        table.append(dict(threshold=t, size=size, target=a, source=b, **values))
    return table


def analyze(ids, predictions, cases):
    rng_a, rng_c = map(np.random.default_rng, np.random.SeedSequence(p.SEED).spawn(2))
    groups = p.bucket(sorted(ids.values(), key=lambda r: r["id"]), lambda r: (*p.product(r), r["role"]))
    summary = dict(split="A", seed=p.SEED, resamples=p.REPS, diagnostic=True,
                   comparisons=[], switches=[], counterexamples=[])
    products, best, pool = [], {}, defaultdict(list)
    for ds, prod, role in sorted(groups):
        if role != "A":
            continue
        rows, cal = groups[ds, prod, role], groups[ds, prod, "calibration"]
        w = p.weights(rows, rng_a)[0][:p.BASE]
        wc = p.weights(cal, rng_c)[0][:p.BASE]
        x, c = matrices(rows, predictions), matrices(cal, predictions)
        group_ids = [r["group_id"] for r in cal]
        fit_data = fit(c[0], group_ids, wc)
        shifts = fit_data[0]/fit_data[1][:, None]
        product = dict(dataset=ds, product=prod, calibration=len(cal), calibration_groups=len(set(group_ids)),
                       contrasts=[], offsets=[dict(source=b, target=a, **interval(shifts[:, i*len(ACTIONS)+j]))
                       for i, a in enumerate(ACTIONS) for j, b in enumerate(ACTIONS) if i != j])
        for pair in PAIRS:
            z = infer(x, c, fit_data, wc, pair)
            check(np.all(np.isfinite(z["cuts"][:, :, 0])), "missing point threshold")
            support, stats = counts(rows, w, z)
            moves = transitions(rows, z)
            pool[ds, pair].append((stats, moves))
            comparisons, switches = summarize([(stats, moves)], pair, ds, prod)
            paths = examples(rows, pair, z, cases, best)
            product["support"] = support
            product["contrasts"].append(dict(candidate=pair[0], reference=pair[1],
                comparisons=comparisons, switches=switches, paths=paths,
                thresholds={k: interval(v) for k, v in zip(VARIANTS, z["cuts"][0])}))
        products.append(product)
    for (ds, pair), parts in pool.items():
        comparison, switches = summarize(parts, pair, ds)
        summary["comparisons"].extend(comparison)
        summary["switches"].append(switches)
    summary["counterexamples"] = [best[k][1] for k in sorted(best)]
    return summary, dict(products=products)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("eval", "cal", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--pred", type=Path, nargs="+", required=True)
    args = parser.parse_args(argv)
    files = [args.eval, args.cal, *args.pred, Path(__file__), Path(p.__file__)]
    evidence = [p.digest(f) for f in files]
    ids = p.manifests(args.eval, args.cal)
    pred, ignored = read_predictions(ids, args.pred)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    with (out/"cases.jsonl").open("x") as f:
        summary, details = analyze(ids, pred, f)
    check(evidence == [p.digest(f) for f in files], "data or implementation changed during analysis")
    p.write(out/"summary.json", summary)
    p.write(out/"details.json", details)
    p.write(out/"audit.json", dict(inputs=evidence, python=sys.version, numpy=np.__version__,
                                  argv=sys.argv if argv is None else argv, ignored=ignored,
                                  outputs=[p.digest(out/name) for name in
                                           ("summary.json", "details.json", "cases.jsonl")]))
    print(json.dumps(dict(summary=str(out/"summary.json"), products=len(details["products"]),
                          ids=len(ids), comparisons=len(summary["comparisons"]))))


if __name__ == "__main__":
    main()

