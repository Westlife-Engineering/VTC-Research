"""Reduce verified E009 score rows to quality and diagnostic tables.

Rate columns ending in _pct and differences ending in _pp use a 0–100 scale.
The report can display two decimals. CSV values retain precision for plotting
and ranking. A blank cell denotes an unavailable estimate.
"""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
E006 = (HERE.parents[2] / "industrial-visual-routing" / "experiments"
        / "E006-diversity-anomaly-suppression")
sys.path.insert(0, str(E006))
from stats_bootstrap6 import (  # noqa: E402
    ArmOrder, BATCH, REPS, SEED, ProductEstimates, aggregate, groups_for,
    intervals, prefix_before, ratio, row_weights,
)


METHODS = ("Vanilla", "Fourier", "DivPrune", "AP", "DINO", "P61")
SELECTORS = METHODS[2:]
PAIRS = tuple((method, "Vanilla") for method in METHODS[1:]) + (("P61", "Fourier"),)
DATASETS = ("VisA", "MVTec")
SIZE_BINS = ("[0,0.05%)", "[0.05%,0.25%)", "[0.25%,1%)", "[1%,5%)", "[5%,100%]")
SIZE_EDGES = (.0005, .0025, .01, .05)
GEOMETRY_FIELDS = ("area", "aspect", "components", "centroid", "largest_fraction", "gt_count")
SAMPLE_FIELDS = (
    "dataset", "split", "id", "category", "group_id", "label", "tiny", "defect_type",
    *GEOMETRY_FIELDS,
)
METHOD_FIELDS = ("method", "score", "threshold", "alarm", "tokens", "covered",
                 "energy", "energy_ac", "rms")
RATE_NAMES = {
    "auroc": "macro_auroc_pct", "ap": "macro_ap_pct", "recall_at_05": "recall_at_5fpr_pct",
    "micro_at_05": "tiny_recall_at_5fpr_pct", "micro_recall": "tiny_recall_pct",
    "recall": "recall_pct", "fpr": "fpr_pct",
}
PAIR_RATE_NAMES = {
    "auroc": "delta_auroc_pp", "ap": "delta_ap_pp", "micro_recall": "delta_tiny_recall_pp",
    "fpr": "delta_fpr_pp", "recall": "delta_recall_pp",
}
SUBSETS = ("all_anomalies", "tiny_anomalies", "normals")


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def validate_geometry(row):
    area = row["area"]
    require(type(row["label"]) is int and row["label"] in (0, 1)
            and type(row["tiny"]) is bool, "invalid label or tiny flag")
    if not row["label"]:
        require(all(row[key] is None for key in GEOMETRY_FIELDS),
                "normal image has defect geometry")
    else:
        require(area is None or (finite(area) and 0 <= area <= 1), "invalid mask area")
    require(row["tiny"] == (area is not None and area < SIZE_EDGES[1]),
            "tiny flag disagrees with original-mask area")
    aspect, components, centroid, largest, grids = (
        row[key] for key in ("aspect", "components", "centroid", "largest_fraction", "gt_count")
    )
    require(aspect is None or (finite(aspect) and aspect > 0), "invalid aspect ratio")
    require(components is None or (type(components) is int and components > 0),
            "invalid connected component count")
    require(centroid is None or (
        isinstance(centroid, list) and len(centroid) == 2
        and all(finite(coordinate) and 0 <= coordinate <= 1 for coordinate in centroid)
    ), "invalid normalized centroid")
    require(largest is None or (
        area is not None and finite(largest) and 0 <= largest <= area + 1e-12
    ), "invalid largest-component fraction")
    require(grids is None or (type(grids) is int and 0 <= grids <= 576),
            "invalid defect-grid count")


def validate_prediction(row):
    method = row["method"]
    require(finite(row["score"]) and finite(row["threshold"]), "nonfinite score or threshold")
    require(type(row["alarm"]) is bool and row["alarm"] == (row["score"] > row["threshold"]),
            "alarm disagrees with strict threshold")
    require(type(row["tokens"]) is int and row["tokens"] == (576 if method == "Vanilla" else 256),
            "observed visual token count disagrees with E009 budget")
    energy, energy_ac, rms = (row[key] for key in ("energy", "energy_ac", "rms"))
    if method == "Fourier":
        # Separate FP32 reductions can round the numerator slightly above the denominator.
        require(all(x is None or (finite(x) and 0 <= x <= 1.000001) for x in (energy, energy_ac)),
                "invalid Fourier energy ratio")
        require(finite(rms) and rms >= 0, "invalid Fourier residual RMS")
    else:
        require(all(x is None for x in (energy, energy_ac, rms)),
                "Fourier diagnostics on another method")
    covered = row["covered"]
    grids = row["gt_count"]
    if method in SELECTORS and grids is not None:
        require(type(covered) is int and 0 <= covered <= min(grids, row["tokens"]),
                "invalid covered defect-grid count")
    else:
        require(covered is None, "coverage is unavailable for this row")


def parse_rows(rows):
    """Require a contiguous six-method block with identical sample metadata."""
    datasets = defaultdict(lambda: {"cal": [], "test": []})
    sample_ids = set()
    groups = {}
    rows = iter(rows)
    while batch := tuple(islice(rows, len(METHODS))):
        sample = batch[0]
        if tuple(row.get("method") for row in batch) != METHODS:
            raise ValueError(f"incomplete or out-of-order method block at {sample.get('id')}")
        require(all(key in row for row in batch for key in SAMPLE_FIELDS + METHOD_FIELDS),
                f"missing joined field at {sample.get('id')}")
        dataset, split, sample_id, category, group_id = (sample[key] for key in SAMPLE_FIELDS[:5])
        require(dataset in DATASETS and split in ("cal", "test")
                and all(isinstance(value, str) and value for value in (sample_id, category, group_id))
                and category != "ALL", "invalid sample keys")
        require((dataset, sample_id) not in sample_ids, f"duplicate sample {dataset}/{sample_id}")
        sample_ids.add((dataset, sample_id))
        require(groups.setdefault((dataset, group_id), (split, category)) == (split, category),
                f"group {dataset}/{group_id} crosses a split or category")
        try:
            validate_geometry(sample)
            require(split != "cal" or not sample["label"], "calibration image is anomalous")
            for row in batch:
                require(all(type(row[key]) is type(sample[key]) and row[key] == sample[key]
                            for key in SAMPLE_FIELDS), "joined method metadata disagrees")
                validate_prediction(row)
        except ValueError as exc:
            raise ValueError(f"{dataset}/{split}/{sample_id}: {exc}") from exc
        datasets[dataset][split].append(batch)

    require(datasets, "analysis input is empty")
    return datasets


def sample_matrix(batches, key, dtype):
    return np.array([[row[key] for row in batch] for batch in batches], dtype=dtype)


def highest_roc_interpolation(order, w_test, n_normal):
    """Interpolate between the upper ends of the two adjacent ROC plateaus.

    Each score-tie block advances as one point. All-positive and unsampled
    blocks at a given FP count can advance recall without advancing FPR.
    The same endpoints and weights determine all and tiny recall.
    """
    weights = w_test[:, order.test_order]
    normal = np.add.reduceat(weights * ~order.positives, order.starts, axis=1, dtype=np.int32)
    cumulative = normal.cumsum(axis=1, dtype=np.int32)
    above = (cumulative * 20 > n_normal[:, None]).argmax(axis=1)
    draws = np.arange(len(above))
    lower_fp = prefix_before(cumulative, above)
    upper_fp = cumulative[draws, above]
    next_jump = cumulative > upper_fp[:, None]
    after_upper = np.where(next_jump.any(axis=1), next_jump.argmax(axis=1), cumulative.shape[1])
    alpha = ratio(.05 * n_normal - lower_fp, upper_fp - lower_fp)
    expected = []
    for positive_mask in (order.micro, order.positives):
        positives = np.add.reduceat(weights * positive_mask, order.starts, axis=1, dtype=np.int32)
        positive_cumulative = positives.cumsum(axis=1, dtype=np.int32)
        lower_tp = prefix_before(positive_cumulative, above)
        upper_tp = prefix_before(positive_cumulative, after_upper)
        expected.append(lower_tp + alpha * (upper_tp - lower_tp))
    return np.stack(expected, axis=1)


@dataclass
class Product:
    estimates: ProductEstimates
    n_size: np.ndarray
    tp_size: np.ndarray
    pair_shared: np.ndarray


def product_bootstrap(cal, test, repetitions, cal_rng, test_rng):
    c_scores = sample_matrix(cal, "score", float)
    t_scores = sample_matrix(test, "score", float)
    cuts = sample_matrix(cal, "threshold", float)[0]
    require(np.all(sample_matrix(cal + test, "threshold", float) == cuts),
            "frozen threshold varies within a category")

    c_rows, t_rows = [batch[0] for batch in cal], [batch[0] for batch in test]
    labels = np.array([0 if not row["label"] else (1 if row["tiny"] else 2) for row in t_rows])
    cal_layout = groups_for([row["group_id"] for row in c_rows], np.zeros(len(cal), dtype=np.int8))
    test_layout = groups_for([row["group_id"] for row in t_rows], labels)
    size_mask = size_membership(t_rows)
    tiny_and_normal_and_positive = np.stack((labels == 1, labels == 0, labels > 0), axis=1)
    pair_masks = tiny_and_normal_and_positive[:, (2, 0, 1)]
    n_draws, n_methods = repetitions + 1, len(METHODS)
    counts = np.empty((n_draws, n_methods, 5))
    totals = np.empty((n_draws, 3), dtype=np.int32)
    auroc, ap = (np.empty((n_draws, n_methods)) for _ in range(2))
    n_size = np.empty((n_draws, len(SIZE_BINS)), dtype=np.int32)
    tp_size = np.empty((n_draws, n_methods, len(SIZE_BINS)), dtype=np.int32)
    pair_shared = np.empty((n_draws, len(PAIRS), len(SUBSETS)), dtype=np.int32)
    orders = [ArmOrder.from_scores(c, t, labels) for c, t in zip(c_scores.T, t_scores.T, strict=True)]

    for begin in range(0, n_draws, BATCH):
        stop = min(begin + BATCH, n_draws)
        take = slice(begin, stop)
        w_cal = row_weights(cal_layout, cal_rng, begin, stop)
        w_test = row_weights(test_layout, test_rng, begin, stop)
        totals[take] = w_test @ tiny_and_normal_and_positive
        n_size[take] = w_test @ size_mask
        alarms = []
        for index, order in enumerate(orders):
            threshold, operating_counts, auroc[take, index], ap[take, index] = order.estimates(
                w_cal, w_test, totals[take, 1], totals[take, 2],
            )
            if begin == 0:
                require(threshold[0] == cuts[index], "frozen threshold disagrees with calibration")
            counts[take, index, :3] = operating_counts[:, :3]
            counts[take, index, 3:] = highest_roc_interpolation(order, w_test, totals[take, 1])
            above = t_scores[:, index] > threshold[:, None]
            alarms.append(above)
            tp_size[take, index] = (w_test * above) @ size_mask
        for index, (method, reference) in enumerate(PAIRS):
            both = alarms[METHODS.index(method)] & alarms[METHODS.index(reference)]
            pair_shared[take, index] = (w_test * both) @ pair_masks

    require(np.array_equal(n_size[:, :2].sum(axis=1), totals[:, 0]),
            "first two size bins disagree with the tiny denominator")
    require(np.array_equal(tp_size[:, :, :2].sum(axis=2), counts[:, :, 0]),
            "first two size bins disagree with tiny detections")
    return Product(ProductEstimates(counts, totals, auroc, ap), n_size, tp_size, pair_shared)


def size_membership(rows):
    return np.array([
        [row["area"] is not None and np.searchsorted(SIZE_EDGES, row["area"], side="right") == index
         for index in range(len(SIZE_BINS))]
        for row in rows
    ], dtype=bool)


def scalar(value):
    return None if not np.isfinite(value) else value.item()


def interval_row(keys, metric, values, unit):
    lower, upper, valid = intervals(values[:, None])
    return dict(
        keys, metric=metric, unit=unit, estimate=scalar(values[0]),
        lower=scalar(lower[0]), upper=scalar(upper[0]), valid_reps=int(valid[0]),
        reps=len(values) - 1, confidence=.95,
    )


def add_intervals(tables, keys, values_by_metric, unit):
    tables["confidence_intervals"].extend(
        interval_row(keys, metric, values, unit) for metric, values in values_by_metric.items()
    )


def quality_rows(tables, key, table, products, test):
    values = aggregate([prod.estimates for prod in products])
    totals = np.sum([prod.estimates.totals for prod in products], axis=0)
    n_tiny, n_normal, n_anomaly = map(int, totals[0])
    ranks = {}
    for source in RATE_NAMES:
        compressed = [value for value in values[source][0, 1:] if np.isfinite(value)]
        ranks[source] = sorted(set(compressed), reverse=(source != "fpr"))[:2]

    for index, method in enumerate(METHODS):
        metrics = {name: values[source][:, index] * 100 for source, name in RATE_NAMES.items()}
        fp, tp, tiny_tp = (int(values[name][0, index]) for name in ("fp", "tp", "micro_tp"))
        row = dict(
            key, method=method, tokens=test[0][index]["tokens"], n_test=len(test),
            n_normal=n_normal, n_anomaly=n_anomaly, n_tiny=n_tiny,
            tiny_tp=tiny_tp, tiny_fn=n_tiny - tiny_tp, tp=tp, fp=fp,
            tn=n_normal - fp, fn=n_anomaly - tp,
            **{name: scalar(rate[0]) for name, rate in metrics.items()},
        )
        for source, name in RATE_NAMES.items():
            point = values[source][0, index]
            row[name + "_compressed_rank"] = (
                ranks[source].index(point) + 1 if index and point in ranks[source] else None
            )
        if key["category"] != "ALL":
            row["delta_auroc_pp_vs_vanilla"] = scalar((values["auroc"][0, index] - values["auroc"][0, 0]) * 100)
        row["at_5fpr_definition"] = "descriptive test ROC interpolation within product, positive weighted"
        tables[table].append(row)
        metric_keys = dict(key, subset="overall", method=method, reference="")
        add_intervals(tables, metric_keys, metrics, "percent")
        tp_dist, fp_dist, tiny_dist = (values[name][:, index] for name in ("tp", "fp", "micro_tp"))
        add_intervals(tables, metric_keys, dict(
            tiny_tp=tiny_dist, tiny_fn=totals[:, 0] - tiny_dist, tp=tp_dist, fp=fp_dist,
            tn=totals[:, 1] - fp_dist, fn=totals[:, 2] - tp_dist,
        ), "images")
    return values


def paired_rows(tables, key, values, products):
    totals = np.sum([prod.estimates.totals for prod in products], axis=0)
    shared = np.sum([prod.pair_shared for prod in products], axis=0)
    for pair_index, (method, reference) in enumerate(PAIRS):
        current, base = METHODS.index(method), METHODS.index(reference)
        for subset_index, (subset, count_key, den_index) in enumerate(zip(
            SUBSETS, ("tp", "micro_tp", "fp"), (2, 0, 1), strict=True,
        )):
            current_n, reference_n = values[count_key][:, current], values[count_key][:, base]
            denominator = totals[:, den_index]
            both = shared[:, pair_index, subset_index]
            lost, recovered = reference_n - both, current_n - both
            neither = denominator - both - lost - recovered
            require(np.all(both >= 0) and np.all(lost >= 0) and np.all(recovered >= 0)
                    and np.all(neither >= 0) and np.array_equal(recovered - lost, current_n - reference_n),
                    "paired transition counts do not reconcile")

            if method == "P61" and reference == "Fourier" and key["category"] == "ALL":
                union = denominator - neither
                union_pct = ratio(union, denominator) * 100
                tables["complementarity"].append(dict(
                    key, subset=subset, n=int(denominator[0]), both=int(both[0]),
                    fourier_only=int(lost[0]), p61_only=int(recovered[0]), neither=int(neither[0]),
                    union_n=int(union[0]), union_pct=scalar(union_pct[0]),
                    metric="fpr" if subset == "normals" else "recall",
                ))
                interval_keys = dict(key, subset=subset, method="Fourier OR P61", reference="")
                add_intervals(tables, interval_keys, {"union_pct": union_pct}, "percent")

            if subset == "normals":
                continue
            metric_keys = dict(key, subset=subset, method=method, reference=reference)
            retention = ratio(both, reference_n) * 100
            changes = dict(
                both_detected=both, lost=lost, recovered=recovered, both_missed=neither,
                net_gain=recovered - lost,
            )
            difference = {name: (values[source][:, current] - values[source][:, base]) * 100
                          for source, name in PAIR_RATE_NAMES.items()
                          if subset == "all_anomalies" or source == "micro_recall"}
            bounds = {name: interval_row(metric_keys, name, vals, "percentage_points")
                      for name, vals in difference.items()}
            tables["paired_comparison"].append(dict(
                metric_keys, n=int(denominator[0]), method_detected=int(current_n[0]),
                reference_detected=int(reference_n[0]), retention_pct=scalar(retention[0]),
                **{name: int(vals[0]) for name, vals in changes.items()},
                **{name: bound["estimate"] for name, bound in bounds.items()},
                **{name + "_" + side: bound[side] for name, bound in bounds.items()
                   for side in ("lower", "upper")},
            ))
            tables["confidence_intervals"].extend(bounds.values())
            add_intervals(tables, metric_keys, changes, "images")
            add_intervals(tables, metric_keys, {"retention_pct": retention}, "percent")


def defect_size_rows(tables, key, products):
    totals = np.sum([part.n_size for part in products], axis=0)
    tp = np.sum([part.tp_size for part in products], axis=0)
    rates = ratio(tp, totals[:, None, :]) * 100
    for bin_index, size_bin in enumerate(SIZE_BINS):
        for index, method in enumerate(METHODS):
            keys = dict(key, subset=size_bin, method=method, reference="")
            recall = rates[:, index, bin_index]
            delta = recall - rates[:, 0, bin_index]
            recall_ci = interval_row(keys, "recall_pct", recall, "percent")
            delta_ci = interval_row(dict(keys, reference="Vanilla"), "delta_recall_pp", delta,
                                    "percentage_points")
            tables["defect_size"].append(dict(
                key, size_bin=size_bin, method=method, n=int(totals[0, bin_index]),
                detected=int(tp[0, index, bin_index]) if totals[0, bin_index] else None,
                recall_pct=recall_ci["estimate"], recall_pct_lower=recall_ci["lower"],
                recall_pct_upper=recall_ci["upper"], delta_recall_pp=delta_ci["estimate"],
                delta_recall_pp_lower=delta_ci["lower"], delta_recall_pp_upper=delta_ci["upper"],
                valid_reps=recall_ci["valid_reps"],
            ))
            tables["confidence_intervals"].extend((recall_ci, delta_ci))


def ratio_pct(count, total):
    return 100 * count / total if total else None


def quantiles(values):
    valid = [value for value in values if value is not None]
    q1, median, q3 = np.quantile(valid, (.25, .5, .75)).tolist() if valid else (None,) * 3
    return dict(n_valid=len(valid), n_missing=len(values) - len(valid), q1=q1, median=median, q3=q3)


def defect_slice_rows(tables, key, test):
    groups = defaultdict(list)
    for batch in test:
        row = batch[0]
        if not row["label"]:
            continue
        aspect, components, centroid = (row[k] for k in ("aspect", "components", "centroid"))
        shape = "NA"
        if aspect is not None:
            shape = "wide (>2)" if aspect > 2 else ("tall (<0.5)" if aspect < .5 else "[0.5,2]")
        connectedness = "NA" if components is None else ("one" if components == 1 else "two_or_more")
        position = "NA"
        if centroid is not None:
            x, y = (min(int(value * 3), 2) for value in centroid)
            position = ("top", "middle", "bottom")[y] + "_" + ("left", "center", "right")[x]
        for dimension, stratum in (
            ("defect_type", row["defect_type"] or "NA"), ("bounding_box_aspect", shape),
            ("connected_regions", connectedness), ("centroid_thirds", position),
        ):
            groups[dimension, stratum].append(batch)
    for (dimension, stratum), batches in sorted(groups.items()):
        alarms = sample_matrix(batches, "alarm", bool)
        for index, method in enumerate(METHODS):
            count = int(alarms[:, index].sum())
            ref_count = int(alarms[:, 0].sum())
            tables["defect_slices"].append(dict(
                key, dimension=dimension, stratum=stratum, method=method, n=len(batches),
                detected=count, recall_pct=ratio_pct(count, len(batches)),
                delta_recall_pp=ratio_pct(count - ref_count, len(batches)),
            ))


def diagnostic_subsets(test):
    labels = np.array([batch[0]["label"] for batch in test], dtype=bool)
    tiny = np.array([batch[0]["tiny"] for batch in test], dtype=bool)
    area = size_membership([batch[0] for batch in test])
    subsets = {
        "all_images": np.ones(len(test), dtype=bool), "normals": ~labels,
        "all_anomalies": labels, "tiny_anomalies": tiny, "other_anomalies": labels & ~tiny,
        "anomalies_missing_mask": labels & ~np.any(area, axis=1),
    }
    subsets.update(zip(SIZE_BINS, area.T, strict=True))
    return subsets


def fourier_rows(tables, key, test, subsets):
    fourier = [batch[1] for batch in test]
    alarmed = np.array([row["alarm"] for row in fourier])
    for subset, mask in subsets.items():
        states = {"all": mask}
        if subset != "all_images":
            states.update(alarmed=mask & alarmed, quiet=mask & ~alarmed)
        for state, use in states.items():
            for metric in ("energy", "energy_ac", "rms"):
                counts = quantiles([row[metric] for row, eligible in zip(fourier, use) if eligible])
                tables["fourier_diagnostics"].append(dict(
                    key, subset=subset, decision=state, metric=metric, n=int(use.sum()), **counts,
                ))


def coverage_rows(tables, key, test, subsets):
    for subset, use in subsets.items():
        if subset in ("all_images", "normals"):
            continue
        for index, method in enumerate(METHODS[1:], 1):
            scope = [batch[index] for batch, include in zip(test, use) if include]
            eligible = [row for row in scope if row["covered"] is not None and row["gt_count"] > 0]
            full = [row for row in eligible if row["covered"] == row["gt_count"]]
            partial = [row for row in eligible if 0 < row["covered"] < row["gt_count"]]
            none = [row for row in eligible if row["covered"] == 0]
            intersected = sum(row["gt_count"] for row in eligible)
            covered = sum(row["covered"] for row in eligible)
            eligible_n = len(eligible)
            n_full, n_partial, n_none = map(len, (full, partial, none))
            covered_pct = quantiles([ratio_pct(row["covered"], row["gt_count"]) for row in eligible])
            tables["coverage"].append(dict(
                key, method=method, subset=subset, n=len(scope), n_with_coverage=eligible_n,
                availability="not_applicable" if method == "Fourier" else "mapped_grid",
                gt_grids=intersected if eligible_n else None, covered_grids=covered if eligible_n else None,
                grid_weighted_coverage_pct=ratio_pct(covered, intersected),
                image_coverage_pct_q1=covered_pct["q1"], image_coverage_pct_median=covered_pct["median"],
                image_coverage_pct_q3=covered_pct["q3"],
                full=n_full if eligible_n else None, partial=n_partial if eligible_n else None,
                omitted=n_none if eligible_n else None, full_pct=ratio_pct(n_full, eligible_n),
                omitted_pct=ratio_pct(n_none, eligible_n),
                full_alarmed=sum(row["alarm"] for row in full) if eligible_n else None,
                full_missed=sum(not row["alarm"] for row in full) if eligible_n else None,
                partial_alarmed=sum(row["alarm"] for row in partial) if eligible_n else None,
                partial_missed=sum(not row["alarm"] for row in partial) if eligible_n else None,
                omitted_alarmed=sum(row["alarm"] for row in none) if eligible_n else None,
                omitted_missed=sum(not row["alarm"] for row in none) if eligible_n else None,
            ))


def grouped(samples):
    result = defaultdict(list)
    for batch in samples:
        result[batch[0]["category"]].append(batch)
    return result


def analyze(rows, repetitions=REPS, seed=SEED):
    datasets = parse_rows(rows)
    tables = defaultdict(list)
    for dataset in DATASETS:
        if dataset not in datasets:
            continue
        calibration, test = (datasets[dataset][split] for split in ("cal", "test"))
        cal_by_cat, test_by_cat = grouped(calibration), grouped(test)
        require(test_by_cat.keys() == cal_by_cat.keys() and bool(test_by_cat),
                f"{dataset} calibration and test must cover the same nonempty set of categories")
        cal_rng, test_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
        products = []
        for category, samples in sorted(test_by_cat.items()):
            cut_samples = sorted(cal_by_cat[category], key=lambda batch: batch[0]["id"])
            samples = sorted(samples, key=lambda batch: batch[0]["id"])
            key = dict(dataset=dataset, category=category)
            try:
                product = product_bootstrap(cut_samples, samples, repetitions, cal_rng, test_rng)
            except ValueError as exc:
                raise ValueError(f"{dataset}/{category}: {exc}") from exc
            products.append(product)
            values = quality_rows(tables, key, "per_category", [product], samples)
            paired_rows(tables, key, values, [product])
            subsets = diagnostic_subsets(samples)
            fourier_rows(tables, key, samples, subsets)
            coverage_rows(tables, key, samples, subsets)
            defect_slice_rows(tables, key, samples)

        key = dict(dataset=dataset, category="ALL")
        values = quality_rows(tables, key, "main_results", products, test)
        paired_rows(tables, key, values, products)
        defect_size_rows(tables, key, products)
        defect_slice_rows(tables, key, test)
        subsets = diagnostic_subsets(test)
        fourier_rows(tables, key, test, subsets)
        coverage_rows(tables, key, test, subsets)

    for row in tables["confidence_intervals"]:
        row["seed"] = seed
    return tables


def write_tables(tables, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        path = out_dir / f"{name}.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Joined calibration and test JSONL")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for E009 summary CSVs")
    args = parser.parse_args()
    with args.input.open(encoding="utf-8") as handle:
        tables = analyze(json.loads(line) for line in handle)
    write_tables(tables, args.out_dir)


if __name__ == "__main__":
    main()
