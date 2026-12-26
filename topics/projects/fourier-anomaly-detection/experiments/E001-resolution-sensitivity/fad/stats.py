"""Paired E001 statistics and frozen development/confirmation rules."""

from collections import defaultdict
import hashlib
import math

import numpy as np

from .metrics import ImageMetrics, group_counts, rows_by_id, summarize

_METRICS = (
    "tiny_recall", "recall", "fpr", "image_auroc", "image_ap", "pixel_ap", "balanced_accuracy",
)
_TOLERANCE = 0.02


def _bootstrap(groups, strata, dataset, category, resamples):
    class_key = hashlib.sha256(f"{dataset}/{category}".encode("utf-8")).digest()
    rng = np.random.default_rng(np.random.SeedSequence([42, int.from_bytes(class_key[:8], "little")]))
    multiplicity = np.zeros((resamples, len(groups)), dtype=np.int64)
    for label in ("normal", "tiny", "other"):
        columns = [i for i, group in enumerate(groups) if strata[group] == label]
        n = len(columns)
        if n:
            multiplicity[:, columns] = rng.multinomial(n, [1 / n] * n, size=resamples)
    return multiplicity


def _metric(base, candidate, draws=()):
    values = [float(value) if value is not None and np.isfinite(value) else None for value in draws]
    finite = [value for value in values if value is not None]
    ci = [float(x) for x in np.quantile(finite, [0.025, 0.975])] if finite else None
    return {
        "base": base,
        "candidate": candidate,
        "delta": None if base is None or candidate is None else candidate - base,
        "ci": ci,
        "degenerate": ci is not None and math.isclose(ci[0], ci[1], abs_tol=1e-12, rel_tol=0),
        "valid_resamples": len(finite),
        "draws": values,
    }


def _transitions(groups, subset, base_correct, candidate_correct):
    selected_groups = groups[subset]
    if not len(selected_groups) or base_correct is None or candidate_correct is None:
        return None
    recovered = subset & ~base_correct & candidate_correct
    regressed = subset & base_correct & ~candidate_correct
    changed = set(groups[recovered | regressed])
    new_errors = set(groups[regressed])
    _, group_sizes = np.unique(selected_groups, return_counts=True)
    n_groups = len(group_sizes)
    return {
        "images": int(subset.sum()),
        "groups": n_groups,
        "one_group_max_fraction": float(group_sizes.max() / subset.sum()),
        "wrong_to_right": int(recovered.sum()),
        "right_to_wrong": int(regressed.sum()),
        "changed_groups": len(changed),
        "new_error_groups": len(new_errors),
        "zero_new_error_upper_95": 1 - 0.05 ** (1 / n_groups) if not new_errors else None,
        "descriptive_only": len(changed) < 5,
    }


def _paired_changes(rows, base, candidate):
    groups = np.array([row["group"] for row in rows], dtype=str)
    subsets = {
        "normal": base.normal,
        "tiny": base.tiny,
        "positive": base.positive,
        "all": np.ones(len(rows), dtype=bool),
    }
    lighting = np.array([str(row["lighting"]) for row in rows], dtype=str)
    light_groups = {"standard": lighting == "standard", "nonstandard": lighting != "standard"}
    predictions = {}
    if base.alarm is not None and candidate.alarm is not None:
        predictions["threshold"] = (base.alarm == base.positive, candidate.alarm == candidate.positive)
    if base.correct is not None and candidate.correct is not None:
        predictions["answer"] = (base.correct, candidate.correct)
    return {
        kind: {
            **{name: _transitions(groups, subset, *correct) for name, subset in subsets.items()},
            "by_lighting": {
                light: {
                    name: _transitions(groups, subset & (lighting == light), *correct)
                    for name, subset in subsets.items()
                }
                for light in sorted(set(lighting))
            },
            "by_lighting_group": {
                light: {
                    name: _transitions(groups, subset & light_subset, *correct)
                    for name, subset in subsets.items()
                }
                for light, light_subset in light_groups.items() if light_subset.any()
            },
        }
        for kind, correct in predictions.items()
    }


def compare(base_rows, candidate_rows, base_calibration, candidate_calibration, *,
            base_pixels=None, candidate_pixels=None, resamples=2000):
    """Compare two arms from one class on their intersecting validated IDs."""
    if resamples < 0:
        raise ValueError("resamples cannot be negative")
    base_index = rows_by_id(base_rows)
    candidate_index = rows_by_id(candidate_rows)
    if base_calibration["ids"] != candidate_calibration["ids"]:
        raise ValueError("paired arms must use identical calibration IDs")
    shared = sorted(base_index.keys() & candidate_index.keys())
    info = list(base_index.values()) + list(candidate_index.values())
    classes = {(row["dataset"], row["category"], row["role"]) for row in info}
    if len(classes) != 1 or classes.pop()[2] not in ("dev", "confirm"):
        raise ValueError("comparison requires one dataset, category and test role")
    for index, calibration in ((base_index, base_calibration), (candidate_index, candidate_calibration)):
        if index and calibration["dataset"] is not None:
            row = next(iter(index.values()))
            if (row["dataset"], row["category"]) != (calibration["dataset"], calibration["category"]):
                raise ValueError("calibration belongs to a different dataset or category")
    for image_id in shared:
        for key in ("dataset", "category", "group", "role", "label", "tiny", "lighting",
                    "width", "height", "mask_pixels"):
            if base_index[image_id][key] != candidate_index[image_id][key]:
                raise ValueError(f"paired metadata disagree on {key}: {image_id}")
    rows = [base_index[image_id] for image_id in shared]
    other_rows = [candidate_index[image_id] for image_id in shared]
    group_info = group_counts(rows)
    groups = sorted(group_info["assignments"])
    image_groups = {row["id"]: row["group"] for row in rows}
    for pixels in (base_pixels, candidate_pixels):
        if pixels is not None and pixels.image_groups != image_groups:
            raise ValueError("pixel AP was computed on different images or groups")
    base = ImageMetrics(rows, base_calibration)
    candidate = ImageMetrics(other_rows, candidate_calibration)
    if (base.correct is None) != (candidate.correct is None):
        raise ValueError("paired arms must use the same scoring branch")
    base_summary = summarize(rows, base_calibration)
    candidate_summary = summarize(other_rows, candidate_calibration)
    dataset, category, role = (info[0][key] for key in ("dataset", "category", "role"))
    pixel_available = base_pixels is not None and candidate_pixels is not None
    base_summary["pixel_ap"] = base_pixels.ap if base_pixels is not None else None
    candidate_summary["pixel_ap"] = candidate_pixels.ap if candidate_pixels is not None else None
    draws = defaultdict(list)
    if resamples and rows:
        multiplicity = _bootstrap(groups, group_info["assignments"], dataset, category, resamples)
        group_columns = {group: i for i, group in enumerate(groups)}
        row_columns = [group_columns[row["group"]] for row in rows]
        for weights in multiplicity[:, row_columns]:
            before = base.compute(weights, diagnostics=False)
            after = candidate.compute(weights, diagnostics=False)
            for key, value in before.items():
                if base_summary[key] is not None and candidate_summary[key] is not None:
                    draws[key].append(
                        after[key] - value if value is not None and after[key] is not None else None
                    )
        if pixel_available and base_pixels.ap is not None and candidate_pixels.ap is not None:
            draws["pixel_ap"] = (
                candidate_pixels.weighted_ap(multiplicity, groups) - base_pixels.weighted_ap(multiplicity, groups)
            )
    return {
        "dataset": dataset,
        "category": category,
        "role": role,
        "base_only_ids": sorted(base_index.keys() - candidate_index.keys()),
        "candidate_only_ids": sorted(candidate_index.keys() - base_index.keys()),
        "common_ids": shared,
        "base": base_summary,
        "candidate": candidate_summary,
        "base_pixels": base_pixels.compact() if base_pixels is not None else None,
        "candidate_pixels": candidate_pixels.compact() if candidate_pixels is not None else None,
        "resamples": resamples,
        "metrics": {
            key: _metric(base_summary[key], candidate_summary[key], draws[key])
            for key in _METRICS
        },
        "changes": _paired_changes(rows, base, candidate),
    }


def _aggregate(entries, names):
    if not entries:
        result = _metric(None, None)
    else:
        draws = ()
        sizes = {len(entry["draws"]) for entry in entries}
        if len(sizes) == 1 and 0 not in sizes:
            draws = np.array([entry["draws"] for entry in entries], dtype=float).mean(axis=0)
        result = _metric(
            sum(entry["base"] for entry in entries) / len(entries),
            sum(entry["candidate"] for entry in entries) / len(entries),
            draws,
        )
    return {**result, "n": len(entries), "participants": names}


def aggregate_comparisons(class_results):
    """Freeze paired classes per metric, then report class and dataset means."""
    results = sorted(class_results, key=lambda item: (item["dataset"], item["category"]))
    keys = [(item["dataset"], item["category"]) for item in results]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate class comparisons")
    if len({item["role"] for item in results}) > 1:
        raise ValueError("development and confirmation cannot be pooled")
    if len({item["resamples"] for item in results}) > 1:
        raise ValueError("class comparisons must use a consistent resample count")

    def macro(items):
        summary = {}
        for key in _METRICS:
            eligible = [
                item for item in items
                if item["metrics"][key]["delta"] is not None
                and item["base"]["counts"]["normal"]
                and item["base"]["counts"]["positive"]
            ]
            summary[key] = _aggregate(
                [item["metrics"][key] for item in eligible],
                [f"{item['dataset']}/{item['category']}" for item in eligible],
            )
        return summary

    datasets = {
        dataset: macro([item for item in results if item["dataset"] == dataset])
        for dataset in ("a2", "real")
    }
    pooled = {}
    for key in _METRICS:
        participants = [dataset for dataset, metrics in datasets.items() if metrics[key]["n"]]
        pooled[key] = _aggregate(
            [datasets[dataset][key] for dataset in participants] if len(participants) == 2 else [],
            participants,
        )
    return {
        "by_dataset": datasets,
        "equal_dataset": pooled,
        "equal_class": macro(results),
        "tiny_sufficient": all(metrics["tiny_recall"]["n"] >= 2 for metrics in datasets.values()),
    }


def compact(value):
    """Drop bootstrap draws from any nested JSON-ready score record."""
    if isinstance(value, dict):
        return {key: compact(item) for key, item in value.items() if key != "draws"}
    if isinstance(value, list):
        return [compact(item) for item in value]
    return value


def development_scores(class_summaries, timing):
    """Collect matched L/M/H development summaries and matched P50s.

    class_summaries maps arms to {(dataset, category): summary}. Each summary
    is a summarize() result with pixel_ap added and comes from shared IDs.
    timing maps the same arms to {"p50": seconds, "rows": realized count}.
    """
    arms = ("L", "M", "H")
    if any(arm not in class_summaries or arm not in timing for arm in arms):
        return {}
    classes = set(class_summaries["M"])
    if (len(classes) != 7 or sum(cls[0] == "a2" for cls in classes) != 4
        or sum(cls[0] == "real" for cls in classes) != 3
        or any(set(class_summaries[arm]) != classes for arm in arms)):
        return {}
    metrics = ("tiny_recall", "fpr", "pixel_ap")
    eligible = {
        key: [
            cls for cls in sorted(classes)
            if all(class_summaries[arm][cls][key] is not None for arm in arms)
        ]
        for key in metrics
    }
    if any(sum(cls[0] == dataset for cls in eligible["tiny_recall"]) < 2 for dataset in ("a2", "real")):
        return {}
    if len(eligible["fpr"]) != 7 or len(eligible["pixel_ap"]) != 7:
        return {}
    selected = {}
    for arm in arms:
        selected[arm] = {
            key: sum(class_summaries[arm][cls][key] for cls in eligible[key]) / len(eligible[key])
            for key in metrics
        }
        selected[arm].update(p50=timing[arm]["p50"], rows=timing[arm]["rows"])
    return selected


def select_development(arms):
    """Select from complete, matched development scores, or retain M."""
    keys = ("tiny_recall", "fpr", "pixel_ap", "p50", "rows")
    if any(
        arm not in arms or any(arms[arm].get(key) is None or not math.isfinite(arms[arm][key]) for key in keys)
        for arm in ("L", "M", "H")
    ):
        return {"selected": "M", "status": "insufficient", "eligible": []}
    eligible = [
        arm for arm in ("L", "M", "H")
        if arms[arm]["fpr"] - arms["M"]["fpr"] <= _TOLERANCE + 1e-12
        and arms["M"]["pixel_ap"] - arms[arm]["pixel_ap"] <= _TOLERANCE + 1e-12
    ]
    best_recall = max(arms[arm]["tiny_recall"] for arm in eligible)
    near_best = [
        arm for arm in eligible if best_recall - arms[arm]["tiny_recall"] <= _TOLERANCE + 1e-12
    ]
    selected = min(near_best, key=lambda arm: (arms[arm]["p50"], arms[arm]["rows"]))
    return {"selected": selected, "status": "selected", "eligible": eligible, "near_best": near_best}


def confirm(selected, comparisons, *, faster=None, scope="equal_dataset", ap_metric="pixel_ap"):
    """Apply the frozen confirmation rule to comparisons named H-M, H-U, L-M."""
    if ap_metric not in ("pixel_ap", "image_ap"):
        raise ValueError("confirmation requires pixel AP or image AP")
    high = {"status": "unresolved"}
    low = {"status": "unresolved"} if selected == "L" else {"status": "not_requested"}

    def read(pair, key):
        summary = comparisons.get(pair, {})
        if scope == "equal_dataset":
            if not summary.get("tiny_sufficient"):
                return {}
            return summary["equal_dataset"][key]
        metrics = summary.get("by_dataset", {}).get(scope, {})
        if metrics.get("tiny_recall", {}).get("n", 0) < 2:
            return {}
        return metrics[key]

    hm, hu = read("H-M", "tiny_recall"), read("H-U", "tiny_recall")
    hm_fpr, hu_fpr = read("H-M", "fpr"), read("H-U", "fpr")
    if hm.get("ci") and hu.get("ci") and all(
        item.get("delta") is not None for item in (hm_fpr, hu_fpr)
    ):
        passes = (
            hm["ci"][0] > 0 and hu["ci"][0] > 0
            and max(hm_fpr["delta"], hu_fpr["delta"]) <= _TOLERANCE + 1e-12
        )
        high = {"status": "supported" if passes else "not_supported"}
    if selected == "L":
        recall, ap, fpr = (read("L-M", key) for key in ("tiny_recall", ap_metric, "fpr"))
        if faster is not None and all(item.get("ci") and not item["degenerate"] for item in (recall, ap, fpr)):
            passes = (
                recall["ci"][0] > -_TOLERANCE and ap["ci"][0] > -_TOLERANCE
                and fpr["ci"][1] < _TOLERANCE and faster
            )
            low = {"status": "supported" if passes else "not_supported"}
    return {"source_detail_upgrade": high, "low_budget": low}
