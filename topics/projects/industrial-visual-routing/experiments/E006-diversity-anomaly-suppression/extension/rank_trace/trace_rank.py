"""Post-hoc ranking trace over signed E006 test scores and route choices."""
import argparse
from collections import defaultdict
from itertools import combinations
import os
from pathlib import Path
import sys

import numpy as np
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
POLICY = "PX2221"
DIRECT = "MS1266"
VISUAL = (DIRECT, "MS0924")
REFERENCE = ("AP192", "D", "DINO192", "AnomalyDINO672")
BINARY = "MS1266_binary"
PRIORITY = "PX2221_high_first"
METHODS = (DIRECT, BINARY, PRIORITY, POLICY, *REFERENCE, "MS0924")
EDGES = ((DIRECT, PRIORITY), (PRIORITY, POLICY), (DIRECT, POLICY))
METRICS = ("ap", "ap_low", "ap_high", "auroc", "auroc_ll", "auroc_lh", "auroc_hl", "auroc_hh")
EPS = 1.e-12


def ensure(condition, description):
    if not condition:
        raise ValueError(description)


def high_first(high, answer):
    """Exact lexicographic rank code for (high, answer), with no numeric offset."""
    _, answer_code = np.unique(answer, return_inverse=True)
    return high.astype(np.int64) * len(answer) + answer_code


def ranks(scores):
    """Return one-based start and end of each image's full tie block."""
    _, group, count = np.unique(-scores, return_inverse=True, return_counts=True)
    end = count.cumsum()
    start = end - count + 1
    return start[group], end[group]


def ranking(y, high, scores):
    ensure(y.dtype == high.dtype == bool and y.shape == high.shape == scores.shape
           and np.isfinite(scores).all() and y.any() and (~y).any(), "invalid ranking inputs")
    _, group, count = np.unique(-scores, return_inverse=True, return_counts=True)
    positives = np.bincount(group[y], minlength=len(count))
    precision = positives.cumsum() / count.cumsum()
    contribution = np.where(y, precision[group] / y.sum(), 0.)
    total_pairs = int(y.sum()) * int((~y).sum())
    result = dict(ap=float(contribution.sum()), ap_low=float(contribution[~high].sum()),
                  ap_high=float(contribution[high].sum()))
    for is_high, a in ((False, "l"), (True, "h")):
        pos = scores[y & (high == is_high)]
        for is_high_neg, b in ((False, "l"), (True, "h")):
            neg = np.sort(scores[~y & (high == is_high_neg)])
            wins = np.searchsorted(neg, pos, "left").sum()
            wins += np.searchsorted(neg, pos, "right").sum()
            result["auroc_" + a + b] = wins / (2 * total_pairs)
    result["auroc"] = sum(result[k] for k in METRICS[4:])
    np.testing.assert_allclose([result["ap"], result["auroc"], result["ap_low"] + result["ap_high"]],
                               [average_precision_score(y, scores), roc_auc_score(y, scores),
                                result["ap"]], atol=EPS, rtol=0.)
    return result


def receipt_links(paths):
    from common6 import hashfile
    return {key: value for purpose, path in paths.items()
            for key, value in ((purpose + "_run", path.parent.name),
                               (purpose + "_sha256", hashfile(path)))}


def read_dataset(ds, original_stamp, stamp, map_stamp, prior, maps):
    from common6 import ALL, keyset, load, run_dir
    from stage6 import load_scores

    phase = "test"
    q, ledger, meta = prior.data(phase, ds, stamp)
    mq, mvalues = maps.data(phase, ds, map_stamp)
    fields = maps.fields(phase, ds, map_stamp)
    bq, raw = load_scores(phase + "-" + ds, original_stamp)
    evidence = {"base": run_dir(phase + "-" + ds) / "accepted.json",
                "map": run_dir(maps.tag(phase, ds)) / "accepted.json",
                "proxy": run_dir(prior.tag(phase, ds)) / "accepted.json"}
    for other in (mq, bq):
        ensure(keyset(q) == keyset(other)
               and all((a["id"], a["gold"], bool(a.get("micro"))) ==
                       (b["id"], b["gold"], bool(b.get("micro")))
                       for a, b in zip(q, other, strict=True)), "image or label mismatch")
    ensure(len({r["id"] for r in q}) == len(q), "duplicate image IDs")
    p = prior.design
    endpoint_columns = tuple(load(evidence["proxy"].parent / "routing.json")["columns"])
    ensure(endpoint_columns == ALL and p.ARMS[:len(ALL)] == maps.m.ARMS[:len(ALL)] == ALL,
           "baseline column identity")
    np.testing.assert_array_equal(ledger[:, :len(ALL)], raw)
    np.testing.assert_array_equal(mvalues[:, :len(ALL)], raw)
    design = p.DESIGN[POLICY]
    ensure(design == dict(arm=POLICY, signal=DIRECT, mode="half", tail=.25, threshold=2.25,
                          rho=.5, eta=0., direction=1, fixed=""), "PX2221 design changed")
    ensure(tuple(p.HOST) == tuple(ALL.index(a) for a in p.FORMULA), "endpoint column order")
    route_signal = fields[:, maps.m.PATHS.index(DIRECT)]
    high = route_signal >= design["threshold"]
    choices = meta["choices"][:, p.PATHS.index(POLICY)]
    answer = ledger[:, p.ARMS.index(POLICY)]
    ensure(np.isin(choices, p.HOST).all() and np.isfinite(route_signal).all(), "invalid selected path")
    np.testing.assert_array_equal(answer, raw[np.arange(len(raw)), choices])
    values = {a: mvalues[:, maps.m.ARMS.index(a)] for a in VISUAL}
    values.update({a: raw[:, ALL.index(a)] for a in REFERENCE})
    values.update({BINARY: high.astype(np.int8), PRIORITY: high_first(high, answer), POLICY: answer})
    return q, values, high, route_signal, choices, evidence


def index_records(rows, select):
    out = {}
    for row in rows:
        if row["arm"] in select:
            key = (row.get("category", "ALL"), row["arm"])
            ensure(key not in out, "duplicate signed table row")
            out[key] = row
    return out


def compare_signed(row, *signed):
    for index in signed:
        other = index[row["category"], row["arm"]]
        np.testing.assert_allclose([row[k] for k in ("ap", "auroc")],
                                   [float(other[k]) for k in ("ap", "auroc")], atol=EPS, rtol=0.)


def signed_tables(ds, map_stamp, proxy_stamp):
    from analysis6 import accepted_table
    from route_statistics import read

    view = ("quality", "by_product")
    proxy = index_records([row for key in view for row in read("proxy-assess-" + ds, key, proxy_stamp)],
                          (POLICY, *REFERENCE))
    visual = index_records([row for key in view for row in read("shape-assess-" + ds, key, map_stamp)],
                           (*VISUAL, *REFERENCE))
    baseline = index_records([row for key in view for row in accepted_table("analysis-" + ds, key)],
                             REFERENCE)
    return {POLICY: (proxy,), **{a: (visual,) for a in VISUAL},
            **{a: (proxy, visual, baseline) for a in REFERENCE}}


def top_k_ksdd2(q, y, values, high, signal, choices, tables):
    from common6 import ALL
    image_ids = np.asarray([r["id"] for r in q])
    blocks = {a: ranks(values[a]) for a in METHODS}
    top = {}
    for a, (start, end) in blocks.items():
        for k in (10, 50, 110):
            mask = start <= k
            ensure(mask.sum() >= k and mask.sum() == end[mask].max(), "incomplete boundary tie")
            hits = mask & y
            tables["top_k"].append(dict(arm=a, k=k, included=int(mask.sum()),
                anomalies=int(hits.sum()), normals=int((mask & ~y).sum()), positives_total=int(y.sum()),
                high_anomalies=int((hits & high).sum()), high_normals=int((mask & ~y & high).sum()),
                precision=hits.sum()/mask.sum(), recall=hits.sum()/y.sum(),
                boundary_tie=int(((start <= k) & (end >= k)).sum())))
            if k == 110:
                top[a] = hits
    for a, b in combinations(METHODS, 2):
        dropped, added = top[a] & ~top[b], top[b] & ~top[a]
        overlap = int((top[a] & top[b]).sum())
        ensure(overlap + dropped.sum() == top[a].sum()
               and overlap + added.sum() == top[b].sum(), "transition count drift")
        tables["top110_transitions"].append(dict(before=a, after=b, shared_anomalies=overlap,
            before_only=int(dropped.sum()), after_only=int(added.sum()),
            before_only_ids="|".join(sorted(image_ids[dropped])),
            after_only_ids="|".join(sorted(image_ids[added]))))

    for a, b in EDGES:
        start, end = blocks[a]
        next_start, next_end = blocks[b]
        selection = (
            ("normals_enter_top110", np.flatnonzero(~y & (start > 110) & (next_start <= 110)),
             next_start, -start),
            ("anomalies_exit_top110", np.flatnonzero(top[a] & ~top[b]), -next_start, start),
            ("anomalies_enter_top110", np.flatnonzero(top[b] & ~top[a]), next_start, -start),
        )
        for case, indices, primary, secondary in selection:
            ix = sorted(indices, key=lambda i: (primary[i], secondary[i], image_ids[i]))[:5]
            for i in ix:
                tables["cases"].append(dict(before=a, after=b, case=case, id=q[i]["id"],
                    image_sha256=q[i]["sha256"], gold=int(y[i]), micro=int(bool(q[i].get("micro"))),
                    band="high" if high[i] else "low", chosen_endpoint=ALL[choices[i]],
                    normalized_ms1266=signal[i], raw_ms1266=values[DIRECT][i],
                    px2221_answer=values[POLICY][i], before_rank_first=start[i],
                    before_rank_last=end[i], after_rank_first=next_start[i], after_rank_last=next_end[i]))


def evaluate_dataset(ds, q, values, high, signal, choices, endpoints, tables, checks):
    from common6 import ALL, digest

    category = np.array([r["category"] for r in q])
    y = np.array([r["gold"] == 1 for r in q])
    products = sorted(set(category))
    rows = []
    for cat in products:
        use = category == cat
        ys, hs, z = y[use], high[use], signal[use]
        ensure(np.array_equal(hs, z >= 2.25), "wrong high-group threshold")
        if hs.any() and (~hs).any():
            ensure(values[DIRECT][use][hs].min() > values[DIRECT][use][~hs].max(),
                   "MS1266 high route is not a contiguous partition of the raw direct rank")
        low, upper = endpoints[cat]
        np.testing.assert_array_equal(choices[use], np.where(hs, ALL.index(upper), ALL.index(low)))
        for a in METHODS:
            metrics = ranking(ys, hs, values[a][use])
            row = dict(dataset=ds, category=cat, products=1, arm=a, **metrics)
            if a in checks:
                compare_signed(row, *checks[a])
            rows.append(row)
        tables["routing"].append(dict(dataset=ds, category=cat, threshold=2.25,
            low_endpoint=low, high_endpoint=upper, low_pos=int((ys & ~hs).sum()),
            low_neg=int((~ys & ~hs).sum()), high_pos=int((ys & hs).sum()),
            high_neg=int((~ys & hs).sum()), at_threshold=int((z == 2.25).sum()),
            ordered_route_sha256=digest([[r["id"], int(h), ALL[c]] for r, h, c in
                zip((q[i] for i in np.flatnonzero(use)), hs, choices[use], strict=True)])))
    for a in METHODS:
        group = [row for row in rows if row["arm"] == a]
        row = dict(dataset=ds, category="ALL", products=len(group), arm=a,
                   **{k: float(np.mean([r[k] for r in group])) for k in METRICS})
        if a in checks:
            compare_signed(row, *checks[a])
        rows.append(row)
    tables["metrics"].extend(rows)
    index = {(r["category"], r["arm"]): r for r in rows}
    for cat in (*products, "ALL"):
        for a, b in EDGES:
            changes = {k: index[cat, b][k] - index[cat, a][k] for k in METRICS}
            if (a, b) == (PRIORITY, POLICY):
                np.testing.assert_allclose([changes["auroc_ll"], changes["auroc_hh"]], 0.,
                                           atol=EPS, rtol=0.)
            if (a, b) == (DIRECT, PRIORITY):
                np.testing.assert_allclose([changes["auroc_lh"], changes["auroc_hl"]], 0.,
                                           atol=EPS, rtol=0.)
            tables["changes"].append(dict(dataset=ds, category=cat, before=a, after=b, **changes))
    if ds == "KSDD2":
        ensure(len(products) == 1 and y.sum() == 110 and len(y) == 1004, "unexpected KSDD2 test cohort")
        top_k_ksdd2(q, y, values, high, signal, choices, tables)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    ensure(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only runtime.sh required")
    sys.path[:0] = [str(HERE.parent), str(HERE.parent / "risk_proxy")]
    import proxy_replay as prior
    from verification.archived import install
    from analysis6 import checked_csv
    from common6 import csv_rows, keyset, hashfile, run_dir
    from route_statistics import read

    maps = prior.prior.prior.maps
    original_stamp = install()
    stamp = prior.check()
    map_stamp = maps.check()
    endpoint_file = HERE.parent / "risk_proxy" / "results" / "endpoints.csv"
    endpoint_rows = [r for r in csv_rows(endpoint_file) if
                     r["signal"] == DIRECT and r["mode"] == "half" and float(r["tail"]) == .25]
    tables = defaultdict(list)
    for ds in ("KSDD2", "VisA", "MVTec"):
        q, values, high, signal, choices, evidence = read_dataset(ds, original_stamp, stamp, map_stamp, prior, maps)
        endpoints = {r["category"]: (r["low"], r["high"]) for r in endpoint_rows if r["dataset"] == ds}
        ensure(len(endpoints) == sum(r["dataset"] == ds for r in endpoint_rows)
               and set(endpoints) == {r["category"] for r in q}, "endpoint witness products")
        signed_endpoints = {r["category"]: (r["low"], r["high"]) for r in
            read("proxy-assess-" + ds, "endpoints", stamp)
            if r["signal"] == DIRECT and r["mode"] == "half" and float(r["tail"]) == .25}
        ensure(signed_endpoints == endpoints, "exported endpoint table differs from signed report")
        checks = signed_tables(ds, map_stamp, stamp)
        for purpose, tag in (("base_assessment", "analysis-" + ds),
                             ("map_assessment", "shape-assess-" + ds),
                             ("proxy_assessment", "proxy-assess-" + ds)):
            evidence[purpose] = run_dir(tag) / "accepted.json"
        evaluate_dataset(ds, q, values, high, signal, choices, endpoints, tables, checks)
        tables["provenance"].append(dict(dataset=ds, order_sha256=keyset(q),
            **receipt_links(evidence), baseline_stamp=original_stamp, map_stamp=map_stamp,
            proxy_stamp=stamp, endpoint_table_sha256=hashfile(endpoint_file),
            analysis_sha256=hashfile(__file__), numpy=np.__version__, sklearn=sklearn.__version__))
        print("verified", ds, len(q), [r for r in tables["metrics"][-len(METHODS):]
                                        if r["arm"] in (DIRECT, PRIORITY, POLICY)], flush=True)
    for name, rows in tables.items():
        print(name, checked_csv(HERE / "results" / (name + ".csv"), rows, args.verify), flush=True)


if __name__ == "__main__":
    main()
