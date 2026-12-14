"""Independently recompute E005 paired intervals with recalibration."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np

from evaluate import read_shards
from protocol import DATASETS, hashfile, require


METRICS = ("micro_recall", "fpr", "recall", "micro_at_05")
REPS = 2000
SEED = 42
BATCH = 128


def stratum(row):
    if not row["gold"]:
        return 0
    return 1 if row["micro"] else 2


def groups_for(rows):
    """Map rows in one category to whole groups and strata by group label set."""
    labels = defaultdict(set)
    for row in rows:
        labels[row["group_id"]].add(stratum(row))
    lookup = {group: j for j, group in enumerate(sorted(labels))}
    strata = defaultdict(list)
    for group, index in lookup.items():
        strata[tuple(sorted(labels[group]))].append(index)
    return [lookup[row["group_id"]] for row in rows], [strata[k] for k in sorted(strata)]


def multiplicities(layout, rng, n_reps):
    row_to_group, strata = layout
    counts = np.zeros((n_reps, sum(map(len, strata))), dtype=np.int32)
    for indices in strata:
        n = len(indices)
        counts[:, indices] = rng.multinomial(n, np.full(n, 1 / n), size=n_reps)
    return counts[:, row_to_group]


def weighted_cutoffs(x, w):
    order = np.argsort(x, kind="stable")
    cumulative = w[:, order].cumsum(axis=1)
    n = cumulative[:, -1]
    require(np.all(n > 0), "empty weighted calibration")
    k = (95 * n + 99) // 100
    return x[order[(cumulative >= k[:, None]).argmax(axis=1)]]


def auc(y, x):
    _, bins = np.unique(x, return_inverse=True)
    positive = np.bincount(bins, weights=y)
    negative = np.bincount(bins, weights=1 - y)
    denom = positive.sum() * negative.sum()
    require(denom > 0, "one-class AUROC")
    return np.dot(positive, negative.cumsum() - negative / 2) / denom


def split_by_category(samples):
    classes, groups = defaultdict(list), {}
    for sid in sorted(samples):
        row = samples[sid]
        cat = row["category"]
        group = row["group_id"]
        require(groups.setdefault(group, cat) == cat, "group crosses product categories")
        classes[cat].append(sid)
    return classes, set(groups)


def ratio(a, b):
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b > 0)


def category_counts(cal, test, label, w_cal, w_test):
    masks = (label == 1, label == 0, label > 0)
    thresholds = weighted_cutoffs(cal, w_cal)
    alarm = w_test * (test[None, :] > thresholds[:, None])
    counts = [alarm[:, mask].sum(axis=1) for mask in masks]
    denoms = [w_test[:, mask].sum(axis=1) for mask in masks]

    # The 5% ROC operating point uses test normals only for descriptive interpolation.
    micro, negative, _ = masks
    normal_scores, normal_weights = test[negative], w_test[:, negative]
    normal_cut = weighted_cutoffs(normal_scores, normal_weights)[:, None]
    strict = (normal_weights * (normal_scores > normal_cut)).sum(axis=1)
    tied = (normal_weights * (normal_scores == normal_cut)).sum(axis=1)
    alpha = ratio(.05 * denoms[1] - strict, tied)
    require(np.all((alpha >= -1e-10) & (alpha <= 1 + 1e-10)), "invalid boundary weight")
    expected = (test[micro] > normal_cut) + alpha[:, None] * (test[micro] == normal_cut)
    counts.append((w_test[:, micro] * expected).sum(axis=1))
    return np.stack(counts, axis=-1), np.stack(denoms + [denoms[0]], axis=-1)


def interval(point, values):
    values = np.asarray(values)
    good = values[np.isfinite(values)]
    bounds = np.quantile(good, (.025, .975)).tolist() if len(good) else None
    return dict(
        difference=float(point) if np.isfinite(point) else None,
        interval_95=bounds,
        valid_repetitions=len(good),
    )


def paired(cal_samples, cal_scores, test_samples, test_scores, cuts, reps=REPS, seed=SEED):
    cal_classes, cal_groups = split_by_category(cal_samples)
    test_classes, test_groups = split_by_category(test_samples)
    require(not (cal_groups & test_groups), "calibration and test groups overlap")
    require(set(cal_classes) == set(test_classes) == set(cuts), "category sets differ")
    require(all(stratum(s) == 0 for s in cal_samples.values()), "positive calibration record")
    methods = sorted(next(iter(cuts.values())))
    require("DY" in methods, "missing DY")
    point_auc = np.zeros(len(methods))
    totals = np.zeros((reps + 1, len(methods), len(METRICS)))
    denominators = np.zeros((reps + 1, len(METRICS)))
    cal_rng, test_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))

    for category, cal_ids in sorted(cal_classes.items()):
        test_ids = test_classes[category]
        require(set(cuts[category]) == set(methods), "arm sets differ")
        ca = np.array([[cal_scores[i][m] for m in methods] for i in cal_ids])
        te = np.array([[test_scores[i][m] for m in methods] for i in test_ids])
        require(np.all(np.isfinite(ca)) and np.all(np.isfinite(te)), "nonfinite score")
        label = np.array([stratum(test_samples[i]) for i in test_ids], dtype=np.int8)
        cal_layout = groups_for([cal_samples[i] for i in cal_ids])
        test_layout = groups_for([test_samples[i] for i in test_ids])
        values = np.array([cuts[category][m]["value"] for m in methods])
        for mid, _ in enumerate(methods):
            point_auc[mid] += auc(label > 0, te[:, mid])
        for start in range(0, reps + 1, BATCH):
            stop = min(start + BATCH, reps + 1)
            n = stop - start - (start == 0)
            w_cal = multiplicities(cal_layout, cal_rng, n)
            w_test = multiplicities(test_layout, test_rng, n)
            if start == 0:
                w_cal = np.concatenate((np.ones((1, len(cal_ids)), dtype=np.int32), w_cal))
                w_test = np.concatenate((np.ones((1, len(test_ids)), dtype=np.int32), w_test))
            for mid, _ in enumerate(methods):
                got, den = category_counts(ca[:, mid], te[:, mid], label, w_cal, w_test)
                if start == 0:
                    cutoff = weighted_cutoffs(ca[:, mid], w_cal[:1])[0]
                    require(cutoff == values[mid], "observed calibration cutoff mismatch")
                totals[start:stop, mid] += got
                if mid == 0:
                    denominators[start:stop] += den

    values = ratio(totals, denominators[:, None, :])
    point_auc /= len(cal_classes)
    dy = methods.index("DY")
    comparisons = {}
    for other_index, other in enumerate(methods):
        if other == "DY":
            continue
        diff = values[:, dy] - values[:, other_index]
        comparisons[other] = {
            name: interval(diff[0, j], diff[1:, j]) for j, name in enumerate(METRICS)
        }
        comparisons[other]["auroc"] = interval(point_auc[dy] - point_auc[other_index], [])
    points = {
        m: dict(auroc=float(point_auc[i]), **{
            name: float(values[0, i, j]) if np.isfinite(values[0, i, j]) else None
            for j, name in enumerate(METRICS)
        })
        for i, m in enumerate(methods)
    }
    return dict(
        seed=seed, repetitions=reps, units="proportion", confidence=0.95,
        comparison_direction="DY minus named comparator",
        same_weight_reference="ST_match" if "ST_match" in methods else "ST",
        n={name: int(denominators[0, i]) for i, name in enumerate(METRICS)},
        points=points, comparisons=comparisons,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    for flag in ("freeze", "cal-folder", "test-folder", "cuts", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    root = Path(os.environ["R"]).resolve(strict=True)
    dest = args.out.resolve()
    require(root.name == "e005" and root.parent.name == ".tmp" and root in dest.parents
            and dest.relative_to(root).parts[0] not in ("inputs", "public", "code"), "private output")
    cal, ca, ca_report = read_shards(args.dataset, "cal", args.cal_folder, args.freeze)
    test, te, te_report = read_shards(args.dataset, "test", args.test_folder, args.freeze)
    archive = json.loads(args.cuts.read_bytes())
    require(te_report["calibration_sha256"] == hashfile(args.cuts), "test used different cuts")
    require(all(archive[key] == ca_report[key] for key in ("protocol", "banks", "shards", "images"))
            and ca_report["banks"] == te_report["banks"], "calibration provenance drift")
    if args.dataset == "KSDD2":
        require(ca_report["banks"] == json.loads(args.freeze.read_bytes())["banks"], "dev bank drift")
    data = paired(cal, ca, test, te, archive["cuts"])
    data.update(dataset=args.dataset, freeze_sha256=hashfile(args.freeze),
                calibration_sha256=hashfile(args.cuts),
                cal_protocol=ca_report["protocol"], test_protocol=te_report["protocol"],
                cal_shards=ca_report["shards"], test_shards=te_report["shards"])
    with dest.open("x", encoding="utf-8") as fp:
        fp.write(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print("intervals", args.dataset, len(cal), len(test), dest, hashfile(dest))


if __name__ == "__main__":
    main()
