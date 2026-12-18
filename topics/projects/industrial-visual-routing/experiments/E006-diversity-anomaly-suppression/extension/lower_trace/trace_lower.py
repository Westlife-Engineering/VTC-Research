"""P20d analysis of the unmodified highest tier, using P20b test scores."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
import zlib

import numpy as np

from ap_trace import EPS, STATES, STRATA, analyze, deletion_stats, direction, effects, ensure
from artifacts import publish, table

HERE = Path(__file__).resolve().parent
PROTOCOL = "daabe11497dc808144d4cc69abdffad8102003a4fdbd608846e39142e6479d20"
MODES = {"answer": "", "offset_only": "ONLY_", "offset_removed": "REM_"}
CENTRAL = {"answer": "central", "offset_only": "central_only", "offset_removed": "central_removed"}
CURVE_PREFIX = {"answer": "", "offset_only": "offset_", "offset_removed": "removed_"}
PRODUCTS = {"VisA": 12, "MVTec": 15, "KSDD2": 1}
TARGETS = ("high_ap_delta", "high_ap_shapley_normal")
TALLY = ("images", "positive", "high_positive", "high_normal", "level_changed_positive",
         "level_changed_normal", "endpoint_changed_positive", "endpoint_changed_normal",
         "score_changed_positive", "score_changed_normal", "high_pos_ahead_fewer",
         "high_pos_ahead_more", "high_neg_ahead_fewer", "high_neg_ahead_more",
         "high_ap_credit_up", "high_ap_credit_down")
RANK_FIELDS = ("positive_at_or_above", "negative_at_or_above", "tied_positive", "tied_negative",
               "ap_credit", "d_positive_at_or_above", "d_negative_at_or_above", "d_ap_credit")
RAW_KEYS = ("dataset", "category", "threshold", "score", "id", "image_sha256")
RANK_HEADER = (*RAW_KEYS, "score_value", "product_positive",
               *(f"{state}_{field}" for state in STATES for field in RANK_FIELDS),
               "shapley_normal", "shapley_anomaly")
DELETE_HEADER = (*RAW_KEYS, "gold", "base_level", "lower_level", "base_endpoint", "lower_endpoint",
                 "base_score", "lower_score", *(f"{k}_{v}" for k in TARGETS for v in ("after", "shift")))


def close(x, expected, context):
    ensure(np.allclose(x, expected, rtol=0, atol=EPS), f"failed AP check: {context}")


class Evidence:
    def __init__(self, root, hashfile):
        self.root = root
        self.hashfile = hashfile
        self.files = {}

    def record(self, path, expected=None):
        ensure(path.resolve().is_relative_to(self.root), f"evidence outside E006: {path}")
        value = self.hashfile(path)
        ensure(expected is None or value == expected, f"unverified parent input: {path}")
        ensure(self.files.setdefault(path, value) == value, f"changed parent input: {path}")
        return value

    def index(self, path, selector, keys, receipt=None):
        self.record(path, None if receipt is None else receipt["sha256"])
        if receipt is not None:
            ensure(path.stat().st_size == receipt["bytes"], f"wrong file length: {path}")
        out = {}
        count = 0
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                count += 1
                if selector(row):
                    key = tuple(row[k] for k in keys)
                    ensure(key not in out, f"duplicate parent row {key}: {path}")
                    out[key] = row
        if receipt is not None:
            ensure(count == receipt["rows"], f"wrong row count: {path}")
        return out

    def signature(self):
        return {str(path.relative_to(self.root)): self.record(path) for path in self.files}


@dataclass
class DatasetInputs:
    query: list
    levels: np.ndarray
    lower_levels: np.ndarray
    selections: np.ndarray
    endpoints: tuple
    scores: np.ndarray
    quality: dict
    products: dict
    transfers: dict
    central: dict
    provenance: dict


def load_dataset(source, study, stats, common, ds, stamp, map_stamp, pairs, public):
    p = study.design
    maps = study.prior.prior.prior.maps
    tags = tuple(study.tag(phase, ds) for phase in ("cal", "test"))
    calibration, test = (common.run_dir(tag) for tag in tags)
    assessment = common.run_dir("tier-assess-" + ds)
    parent = source.record(test / "accepted.json")
    route = common.load(test / "routing.json")
    route_config = common.load(test / "config.json")
    test_receipt = common.load(test / "accepted.json")
    cal_receipt = common.load(calibration / "accepted.json")
    cuts = source.record(calibration / "cuts.json", test_receipt["cuts"])
    lock = source.record(study.LOCK)
    q, matrix, meta = study.data("test", ds, stamp)
    ensure(test_receipt["stamp"] == cal_receipt["stamp"] == route["stamp"] == stamp
           and test_receipt["dataset"] == cal_receipt["dataset"] == ds
           and test_receipt["phase"] == "test" and cal_receipt["phase"] == "cal"
           and test_receipt["images"] == len(q)
           and test_receipt["run"] == route["run"] == route_config["run"] == test.name
           and cal_receipt["run"] == calibration.name and cal_receipt["cuts"] == cuts
           and tuple(route["columns"]) == common.ALL and set(meta) == {"choices", "shift"}
           and route_config["scope"] == dict(experiment=stamp, seal=lock, phase="test", dataset=ds,
                                             parents_sha=test_receipt["parents"])
           and test_receipt["sealed"] >= route["sealed"] >= route_config["created"] >= cal_receipt["sealed"]
           and source.record(test / "routing.json", test_receipt["routing"]) == test_receipt["routing"],
           f"P20b replay lineage for {ds}")
    source.record(test / "config.json")
    cal = source.record(calibration / "accepted.json", test_receipt["parents"][tags[0]])
    ensure(matrix.shape == (len(q), len(p.ARMS)) and matrix.dtype == np.dtype("float64")
           and meta["choices"].shape == meta["shift"].shape == (len(q), len(p.PATHS)),
           f"signed matrix dimensions for {ds}")
    ensure(len({r["id"] for r in q}) == len(q) and {r["gold"] for r in q} == {0, 1},
           f"invalid test cohort for {ds}")

    map_key = maps.tag("test", ds)
    map_stamp_file = common.run_dir(map_key) / "accepted.json"
    source.record(map_stamp_file, test_receipt["parents"][map_key])
    fields = p.fields(maps.fields("test", ds, map_stamp)[:, study.INDEX])
    level_for = p.old.prior.levels_for
    grid = np.asarray(p.T)
    levels = level_for(fields["mean"], 4, grid)
    lower_levels = np.where(levels == 3, levels, level_for(fields["minimum"], 4, grid))
    ensure((lower_levels <= levels).all(), "the lower intervention raised a band")

    arm_idx = {a: i for i, a in enumerate(p.ARMS)}
    path_idx = {a: i for i, a in enumerate(p.PATHS)}
    policy_indices = [[path_idx[a] for a in pair] for pair in pairs]
    scores_indices = [[arm_idx[prefix + a] for a in pair]
                      for pair in pairs for prefix in MODES.values()]
    selections = meta["choices"][:, policy_indices]
    offset = meta["shift"][:, policy_indices]
    values = matrix[:, scores_indices].reshape(len(q), len(pairs), len(MODES), 2)
    ensure(np.isin(selections, p.HOST).all() and np.isfinite(values).all()
           and np.isfinite(offset).all(), f"invalid P20b entries for {ds}")
    same_level = levels == lower_levels
    ensure(np.array_equal(selections[:, :, 0][same_level], selections[:, :, 1][same_level])
           and np.array_equal(offset[:, :, 0][same_level], offset[:, :, 1][same_level]),
           f"signed selections or offsets moved while their band stayed fixed for {ds}")
    raw = matrix[np.arange(len(q))[:, None, None], selections]
    np.testing.assert_array_equal(values[:, :, 0], raw)
    np.testing.assert_array_equal(values[:, :, 1], matrix[:, common.ALL.index("AP192"), None, None] + offset)
    np.testing.assert_array_equal(values[:, :, 2], raw - offset)

    report_path = assessment / "report/accepted.json"
    report_checksum = source.record(report_path, public["tables"])
    estimates = source.record(assessment / "accepted.json", public["estimates"])
    registered = source.record(assessment / "config.json")
    report = common.load(report_path)
    accepted = common.load(assessment / "accepted.json")
    registered_design = common.load(assessment / "config.json")
    config = stats.versioned(ds, p.ARMS, stamp, tags)
    ensure(report["source"] == estimates and report["stamp"] == public["protocol"] == stamp
           and assessment.name == accepted["run"] == public["run"] == registered_design["run"]
           and accepted["registered"] == registered and accepted["config"] == config
           and config["parents"] == dict(zip(tags, (cal, parent), strict=True))
           and registered_design["scope"]["design"] == config
           and registered_design["parents"] == [calibration.name, test.name]
           and sorted(accepted["categories"]) == sorted({r["category"] for r in q})
           and len(accepted["categories"]) == PRODUCTS[ds]
           and report["sealed"] >= accepted["sealed"] >= registered_design["created"] >= test_receipt["sealed"],
           f"P20b assessment lineage for {ds}")

    def signed(name, selector, keys):
        rows = source.index(assessment / "report" / (name + ".csv"), selector, keys,
                            report["files"][name])
        ensure(all(row["dataset"] == ds for row in rows.values()), f"mismatched dataset in {name}")
        return rows

    arms = {prefix + a for pair in pairs for a in pair for prefix in MODES.values()}
    raw_arms = {a for pair in pairs for a in pair}

    def central_row(row):
        return row["contrast"] == "mean_U4_lower" and row["metric"] == "ap"

    quality = signed("quality", lambda r: r["arm"] in arms, ("arm",))
    products = signed("by_product", lambda r: r["arm"] in arms, ("category", "arm"))
    transfers = signed("transfers", lambda r: r["arm"] in raw_arms, ("category", "arm"))
    central = {score: signed(name, central_row, ("contrast", "metric"))["mean_U4_lower", "ap"]
               for score, name in CENTRAL.items()}
    cats = set(accepted["categories"])
    ensure(set(quality) == {(a,) for a in arms}
           and set(products) == {(c, a) for c in cats for a in arms}
           and set(transfers) == {(c, a) for c in cats for a in raw_arms}, f"incomplete signed tables for {ds}")
    provenance = dict(test_run=test.name, calibration_run=calibration.name, map_run=map_stamp_file.parent.name,
                      assessment_run=assessment.name, assessment_report=report_checksum,
                      score_sha256=test_receipt["scores"], score_order=test_receipt["order"],
                      route_arrays=route["arrays"], test_parents=test_receipt["parents"])
    return DatasetInputs(q, levels, lower_levels, selections, common.ALL, values, quality, products,
                         transfers, central, provenance)


@dataclass
class Point:
    tally: np.ndarray
    metrics: dict
    deleted: np.ndarray


def ap_metrics(ranks):
    names = ("low_ap", "high_ap", "ap")
    values = np.asarray([r.ap for r in ranks])
    changes = effects(values)
    output = {}
    for i, name in enumerate(names):
        output.update({name + "_" + suffix: values[k, i] for k, suffix in enumerate(STATES)})
        output.update({name + "_" + suffix: arr[i] for suffix, arr in
                       zip(("delta", "shapley_normal", "shapley_anomaly"), changes, strict=True)})
    return output


def count_changes(y, high, level, endpoint, score, ranks):
    use = y & high
    before, after = ranks[0], ranks[-1]
    pos = (after.at_or_above_pos - before.at_or_above_pos)[use]
    neg = (after.at_or_above_neg - before.at_or_above_neg)[use]
    credit = direction((after.credit - before.credit)[use])
    return np.asarray([len(y), y.sum(), use.sum(), (high & ~y).sum(),
                       *((mask & lab).sum() for mask in (level, endpoint, score) for lab in (y, ~y)),
                       (pos < 0).sum(), (pos > 0).sum(), (neg < 0).sum(), (neg > 0).sum(),
                       (credit > 0).sum(), (credit < 0).sum()], dtype=np.int64)


def raw_rows(sinks, keys, q, y, levels, choices, endpoints, scores, ranks, point):
    base, lower = scores.T
    original, revised = levels.T
    ap_delta = np.stack([r.credit for r in ranks])
    _, normal, anomaly = effects(ap_delta)
    for i, row in enumerate(q):
        key = dict(**keys, id=row["id"], image_sha256=row["sha256"])
        values = dict(**key, gold=int(y[i]), base_level=original[i], lower_level=revised[i],
                      base_endpoint=endpoints[choices[i, 0]], lower_endpoint=endpoints[choices[i, 1]],
                      base_score=base[i], lower_score=lower[i])
        for j, target in enumerate(TARGETS):
            later = point.deleted[i, j]
            values[target + "_after"] = later if np.isfinite(later) else ""
            values[target + "_shift"] = later - point.metrics[target] if np.isfinite(later) else ""
        sinks["leave_one_out"].write(values)
    before = ranks[0]
    for i in np.flatnonzero(y & (original == 3)):
        row = q[i]
        values = dict(**keys, id=row["id"], image_sha256=row["sha256"],
                      score_value=base[i], product_positive=int(point.tally[1]))
        for state, ranked in zip(STATES, ranks, strict=True):
            fields = (ranked.at_or_above_pos[i], ranked.at_or_above_neg[i], ranked.tied_pos[i],
                      ranked.tied_neg[i], ranked.credit[i],
                      ranked.at_or_above_pos[i] - before.at_or_above_pos[i],
                      ranked.at_or_above_neg[i] - before.at_or_above_neg[i], ranked.credit[i] - before.credit[i])
            values.update({f"{state}_{k}": value for k, value in zip(RANK_FIELDS, fields, strict=True)})
        values.update(shapley_normal=normal[i], shapley_anomaly=anomaly[i])
        sinks["high_positive"].write(values)


def check_product(data, cat, pair, mode, keys, point):
    prefix = MODES[mode]
    for arm, state in zip(pair, ("base", "lower"), strict=True):
        report = data.products[cat, prefix + arm]
        close(point.metrics["ap_" + state], float(report["ap"]), (*keys.values(), prefix + arm))
        ensure(float(report["positive"]) == point.tally[1]
               and float(report["normal"]) == point.tally[0] - point.tally[1], "P20b product denominators")
        ref = data.transfers[cat, arm]
        ensure(ref["base"] == pair[0] and int(ref["top_pos"]) == point.tally[2]
               and int(ref["top_n"]) == point.tally[2] + point.tally[3] and int(ref["drop"]) == 0,
               "P20b product grouping")
        if state == "lower":
            ensure(int(ref["level_change"]) == point.tally[4] + point.tally[5]
                   and int(ref["endpoint_change"]) == point.tally[6] + point.tally[7],
                   "P20b product route changes")
        if mode == "answer":
            for part in ("low_ap", "high_ap"):
                close(point.metrics[f"{part}_{state}"], float(ref[part]), (*keys.values(), arm, part))


def reduce_points(points):
    """Mean over a single product's grid, keeping each image paired across thresholds."""
    if len(points) == 1:
        return points[0]
    return Point(np.mean([p.tally for p in points], axis=0),
                 {key: np.mean([p.metrics[key] for p in points]) for key in points[0].metrics},
                 np.mean([p.deleted for p in points], axis=0))


def report_group(sink, deletions, labels, points, keys, pair):
    """Macro AP and leave-one-out over the test set, changing only the deleted image's product."""
    total = len(points)
    metrics = {k: np.mean([p.metrics[k] for p in points]) for k in points[0].metrics}
    tally = np.sum([p.tally for p in points], axis=0)
    sink.write(dict(**keys, products=total, base_arm=pair[0], lower_arm=pair[1],
                    **dict(zip(TALLY, tally, strict=True)), **metrics))
    for j, target in enumerate(TARGETS):
        full = metrics[target]
        for label, value in (("normal", False), ("anomaly", True)):
            shifted = np.concatenate([full + (p.deleted[y == value, j] - p.metrics[target]) / total
                                      for y, p in zip(labels, points, strict=True)])
            deletions.write(dict(**keys, products=total, label=label, target=target,
                                 full=full, **deletion_stats(full, shifted)))
    return metrics


def check_macro(data, ds, t, pair, mode, metrics, curves):
    public_prefix = CURVE_PREFIX[mode]
    signed_prefix = MODES[mode]
    for arm, state in zip(pair, ("base", "lower"), strict=True):
        curve = curves[ds, arm]
        ensure(float(curve["threshold"]) == t and curve["base"] == pair[0]
               and curve["rule"] == state, "P20b published curve indexing")
        ap = metrics["ap_" + state]
        close(ap, float(data.quality[signed_prefix + arm,]["ap"]), (ds, t, mode, state, "macro AP"))
        close(ap, float(curve[public_prefix + "ap"]), (ds, t, mode, state, "P20b curve"))
        if mode == "answer":
            for part in ("low_ap", "high_ap"):
                close(metrics[f"{part}_{state}"], float(curve[part]), (ds, t, state, part))
    lower = curves[ds, pair[1]]
    close(metrics["ap_delta"], float(lower[public_prefix + "d_ap"]), (ds, t, mode, "macro AP difference"))
    close(metrics["ap_delta"], metrics["high_ap_delta"] + metrics["low_ap_delta"],
          (ds, t, mode, "macro stratum differences"))
    if mode == "answer":
        for part in ("low_ap", "high_ap"):
            close(metrics[part + "_delta"], float(lower["d_" + part]), (ds, t, part, "P20b stratum difference"))


def analyze_dataset(data, ds, grid, pairs, curves, public_central, sinks):
    cats = defaultdict(list)
    for i, row in enumerate(data.query):
        cats[row["category"]].append(i)
    labels = {}
    lookup = {}
    for cat, indices in sorted(cats.items()):
        idx = np.asarray(indices)
        q = [data.query[i] for i in idx]
        y = np.array([bool(row["gold"]) for row in q])
        labels[cat] = y
        parts = {}
        for j, (t, pair) in enumerate(zip(grid, pairs, strict=True)):
            levels = np.column_stack((data.levels[idx, j], data.lower_levels[idx, j]))
            choices = data.selections[idx, j]
            level, endpoint = (x[:, 0] != x[:, 1] for x in (levels, choices))
            for k, mode in enumerate(MODES):
                scores = data.scores[idx, j, k]
                base, lower = scores.T
                ranks, deleted = analyze(y, levels[:, 0] == 3, base, lower)
                point = Point(count_changes(y, levels[:, 0] == 3, level, endpoint, base != lower, ranks),
                              ap_metrics(ranks), deleted)
                keys = dict(dataset=ds, category=cat, threshold=t, score=mode)
                check_product(data, cat, pair, mode, keys, point)
                raw_rows(sinks, keys, q, y, levels, choices, data.endpoints, scores, ranks, point)
                parts[t, mode] = point
        lookup[cat] = parts

    levels = [("threshold", t, [t], pair) for t, pair in zip(grid, pairs, strict=True)]
    levels.extend((("central_1_to_3", "", [t for t in grid if 1 <= t <= 3], ("", "")),
                   ("all_thresholds", "", grid, ("", ""))))
    for scope, t, group, pair in levels:
        for mode in MODES:
            key = dict(dataset=ds, scope=scope, threshold=t, thresholds=len(group), score=mode)
            points = [reduce_points([parts[v, mode] for v in group]) for parts in lookup.values()]
            for (cat, y), p in zip(labels.items(), points, strict=True):
                report_group(sinks["products"], sinks["deletion_summary"], [y], [p],
                             dict(**key, category=cat), pair)
            result = report_group(sinks["overall"], sinks["deletion_summary"], list(labels.values()), points,
                                  dict(**key, category="ALL"), pair)
            if scope == "threshold":
                check_macro(data, ds, t, pair, mode, result, curves)
            if scope == "central_1_to_3":
                close(result["ap_delta"], float(data.central[mode]["delta"]), (ds, mode, "signed P20b central"))
                close(result["ap_delta"], float(public_central[ds, mode]["delta"]), (ds, mode, "public P20b central"))


def run(sinks=None):
    ensure(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.environ.get("PYTHONDONTWRITEBYTECODE") == "1",
           "source E006 runtime.sh before running this CPU diagnostic")
    sys.path[:0] = [str(HERE.parent), str(HERE.parent / "top_tier")]
    import common6 as common
    import tier_replay as study
    import route_statistics as stats

    source = Evidence(common.ROOT, common.hashfile)
    origin = study.install()
    stamp = study.check()
    source.record(study.LOCK)
    ensure(stamp == PROTOCOL and common.load(study.LOCK)["spec"]["parent"] == origin,
           "wrong P20b or E006 protocol")
    maps = study.prior.prior.prior.maps
    map_stamp = maps.check()
    source.record(maps.LOCK)

    p = study.design
    grid = p.T
    ensure(len(grid) == len(set(grid)) == 33 and sum(1 <= t <= 3 for t in grid) == 15
           and tuple(p.SIGNALS) == ("MS1339", "MS0025", "MS0924", "MS1266")
           and p.fields.__module__ == p.__name__, "unexpected P20b design")
    pairs = [(p.key("mean", "U4", t), p.key("mean", "U4", t, "lower")) for t in grid]
    arms = {a for pair in pairs for a in pair}
    published = source.index(p.OUT / "receipts.csv", lambda r: True, ("dataset",))
    curves = source.index(p.OUT / "curves.csv", lambda r: r["arm"] in arms, ("dataset", "arm"))
    ensure(set(published) == {(ds,) for ds in common.DS}
           and set(curves) == {(ds, a) for ds in common.DS for a in arms}
           and len(arms) == 66
           and all(r["signal"] == "mean" and r["mode"] == "U4" for r in curves.values()),
           "published P20b grid")
    central = {}
    for mode, name in CENTRAL.items():
        rows = source.index(p.OUT / (name + ".csv"),
                            lambda r: r["contrast"] == "mean_U4_lower" and r["metric"] == "ap",
                            ("dataset",))
        ensure(set(rows) == set(published), f"missing public P20b {name} rows")
        central.update({(ds, mode): rows[ds,] for ds in common.DS})

    evidence = {}
    for ds in common.DS:
        inputs = load_dataset(source, study, stats, common, ds, stamp, map_stamp, pairs, published[ds,])
        for mode in MODES:
            ensure(central[ds, mode] == inputs.central[mode], f"public P20b central differs: {ds} {mode}")
        evidence[ds] = inputs.provenance
        if sinks is not None:
            expected = {
                "leave_one_out": len(inputs.query) * len(grid) * len(MODES),
                "high_positive": int(np.count_nonzero((inputs.levels == 3) &
                                   np.array([r["gold"] for r in inputs.query], bool)[:, None])) * len(MODES),
                "products": PRODUCTS[ds] * (len(grid) + 2) * len(MODES),
                "overall": (len(grid) + 2) * len(MODES),
                "deletion_summary": (PRODUCTS[ds] + 1) * (len(grid) + 2) * len(MODES) * 2 * len(TARGETS),
            }
            before = {k: t.rows for k, t in sinks.items()}
            analyze_dataset(inputs, ds, grid, pairs, curves, central, sinks)
            ensure(all(sinks[k].rows - before[k] == n for k, n in expected.items()), "output row count")
        print("verified P20b inputs", ds, len(inputs.query), "and AP reconstruction" if sinks else "", flush=True)
    ensure(stamp == study.check() and map_stamp == maps.check(), "parent protocol changed")
    for name in ("trace_lower.py", "ap_trace.py", "artifacts.py", "test_trace_lower.py", "USAGE.md", "PLAN.md"):
        source.record(HERE / name)
    source.record(HERE.parents[1] / "runtime.sh")
    return dict(study="E006/P20d", p20b=stamp, maps=map_stamp, e006=origin, score_modes=list(MODES),
                grid=list(grid), central_grid=[t for t in grid if 1 <= t <= 3], sources=source.signature(),
                parents=evidence, runtime=dict(python=platform.python_version(), numpy=np.__version__,
                                               zlib=zlib.ZLIB_RUNTIME_VERSION))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="rebuild and compare all output bytes")
    mode.add_argument("--check-parents", action="store_true", help="check signed P20b inputs without computing AP")
    args = parser.parse_args()
    if args.check_parents:
        print("P20b parent verification", run()["p20b"], flush=True)
        return
    ensure(os.environ.get("R"), "source E006 runtime.sh")
    runtime = Path(os.environ["R"])
    ensure(runtime.resolve() == HERE.parents[6] / ".tmp/e006", "wrong E006 runtime")
    root = runtime.parent.parent
    out = HERE / "results"
    raw = runtime / "extension/lower_trace"
    files = {"overall": out / "overall.csv", "products": out / "products.csv",
             "deletion_summary": out / "deletion_summary.csv", "high_positive": raw / "high_positive.csv.gz",
             "leave_one_out": raw / "leave_one_out.csv.gz"}
    headers = {"high_positive": RANK_HEADER, "leave_one_out": DELETE_HEADER}
    with TemporaryDirectory(prefix="p20d-", dir=runtime / "tmp") as temp:
        paths = {key: Path(temp) / dest.name for key, dest in files.items()}
        with ExitStack() as stack:
            sinks = {k: stack.enter_context(table(path, headers.get(k))) for k, path in paths.items()}
            spec = run(sinks)
        from common6 import digest, hashfile
        spec["artifacts"] = {k: dict(path=str(files[k].relative_to(root)), rows=sinks[k].rows,
                                    bytes=path.stat().st_size, sha256=hashfile(path))
                             for k, path in paths.items()}
        rec = dict(stamp=digest(spec), spec=spec)
        scratch_receipt = Path(temp) / "receipt.json"
        scratch_receipt.write_text(json.dumps(rec, sort_keys=True, indent=2, allow_nan=False) + "\n",
                                   encoding="utf-8")
        publish([*((paths[k], dest) for k, dest in files.items()), (scratch_receipt, out / "receipt.json")],
                args.verify)
    print("P20d receipt", rec["stamp"], "verified" if args.verify else "accepted", flush=True)


if __name__ == "__main__":
    main()
