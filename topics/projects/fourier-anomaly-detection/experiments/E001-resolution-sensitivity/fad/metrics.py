"""Image-level metrics for the frozen E001 scoring protocol."""

from collections import Counter, defaultdict
import math

import numpy as np


def rows_by_id(rows):
    result = {}
    classes = set()
    for row in rows:
        image_id = row["id"]
        if image_id in result:
            raise ValueError(f"duplicate image ID: {image_id}")
        classes.add((row["dataset"], row["category"]))
        if row["label"] not in (0, 1) or (row["tiny"] and row["label"] != 1):
            raise ValueError(f"invalid image label or tiny flag: {image_id}")
        if not math.isfinite(row["score"]):
            raise ValueError(f"non-finite image score: {image_id}")
        if "answer" in row and row["answer"] not in (None, 0, 1):
            raise ValueError(f"invalid parsed answer: {image_id}")
        result[image_id] = row
    if len(classes) > 1:
        raise ValueError("image metrics require one dataset and category")
    return result


def calibrate(rows):
    """Use exactly one standard-light or C1 normal calibration row per group."""
    rows = list(rows_by_id(rows).values())
    groups = {row["group"] for row in rows}
    if len(groups) != len(rows) or any(
        row["label"] != 0 or row["role"] != "cal" or row["lighting"] != "standard" for row in rows
    ):
        raise ValueError("calibration requires one standard-light normal cal row per group")
    scores = sorted(row["score"] for row in rows)
    n = len(scores)
    rank = (95 * (n + 1) + 99) // 100
    threshold = float(scores[rank - 1]) if n >= 19 else None
    return {
        "n": n,
        "rank": rank if threshold is not None else None,
        "threshold": threshold,
        "ties": scores.count(threshold) if threshold is not None else None,
        "false_positives": sum(x > threshold for x in scores) if threshold is not None else None,
        "ids": sorted(row["id"] for row in rows),
        "dataset": rows[0]["dataset"] if rows else None,
        "category": rows[0]["category"] if rows else None,
    }


def require_calibration_class(rows, calibration):
    if rows and calibration["dataset"] is not None and (
        rows[0]["dataset"], rows[0]["category"]
    ) != (calibration["dataset"], calibration["category"]):
        raise ValueError("calibration belongs to a different dataset or category")
    calibration_ids = set(calibration["ids"])
    if any(row["id"] in calibration_ids for row in rows):
        raise ValueError("calibration IDs cannot enter test metrics")
    roles = {row["role"] for row in rows}
    if not roles <= {"dev", "confirm"} or len(roles) > 1:
        raise ValueError("image metrics require one test role")


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


class ImageMetrics:
    """Precompute score ties once and evaluate each resample with integer weights."""

    def __init__(self, rows, calibration):
        self.rows = rows
        require_calibration_class(rows, calibration)
        self.threshold = calibration["threshold"]
        self.scores = np.array([row["score"] for row in rows], dtype=np.float64)
        self.positive = np.array([row["label"] == 1 for row in rows], dtype=bool)
        self.normal = ~self.positive
        self.tiny = np.array([row["tiny"] for row in rows], dtype=bool)
        self.order = np.argsort(-self.scores, kind="stable")
        ordered = self.scores[self.order]
        self.ends = (
            np.flatnonzero(np.r_[ordered[:-1] != ordered[1:], True])
            if len(rows) else np.array([], dtype=int)
        )
        self.alarm = self.scores > self.threshold if self.threshold is not None else None
        self.correct = None
        if any("answer" in row for row in rows):
            if any("answer" not in row for row in rows):
                raise ValueError("language answer fields must be present on all rows")
            self.correct = np.array([row["answer"] == row["label"] for row in rows], dtype=bool)

    def compute(self, weights=None, *, diagnostics=True):
        if weights is None:
            weights = np.ones(len(self.rows), dtype=np.int64)
        wp, wn, wt = weights * self.positive, weights * self.normal, weights * self.tiny
        positives, normals, tiny = int(wp.sum()), int(wn.sum()), int(wt.sum())
        result = dict.fromkeys((
            "tiny_recall", "recall", "fpr", "image_auroc", "image_ap", "balanced_accuracy"
        ))
        if self.alarm is not None:
            result.update(
                tiny_recall=_ratio(wt[self.alarm].sum(), tiny),
                recall=_ratio(wp[self.alarm].sum(), positives),
                fpr=_ratio(wn[self.alarm].sum(), normals),
            )
        if positives and normals:
            tp = np.cumsum(wp[self.order])[self.ends]
            fp = np.cumsum(wn[self.order])[self.ends]
            prev_tp = np.r_[0, tp[:-1]]
            prev_fp = np.r_[0, fp[:-1]]
            total = tp + fp
            precision = np.divide(tp, total, out=np.zeros(len(tp), dtype=float), where=total > 0)
            result["image_ap"] = float(np.dot(tp - prev_tp, precision) / positives)
            trapezoid = np.dot((tp + prev_tp).astype(float), fp - prev_fp)
            result["image_auroc"] = float(trapezoid / (2 * positives * normals))
            if self.correct is not None:
                result["balanced_accuracy"] = float(
                    (wp[self.correct].sum() / positives + wn[self.correct].sum() / normals) / 2
                )
        if not diagnostics:
            return result

        result["roc_recall_at_5pct"] = None
        result["roc_tiny_recall_at_5pct"] = None
        if positives and normals:
            allowed = fp * 20 <= normals
            result["roc_recall_at_5pct"] = float(np.max(tp[allowed], initial=0) / positives)
            if tiny:
                tiny_tp = np.cumsum(wt[self.order])[self.ends]
                result["roc_tiny_recall_at_5pct"] = float(np.max(tiny_tp[allowed], initial=0) / tiny)
        ties = self.scores == self.threshold if self.alarm is not None else None
        result["counts"] = {
            "normal": normals,
            "positive": positives,
            "tiny": tiny,
            "false_positives": int(wn[self.alarm].sum()) if self.alarm is not None else None,
            "true_positives": int(wp[self.alarm].sum()) if self.alarm is not None else None,
            "tiny_detected": int(wt[self.alarm].sum()) if self.alarm is not None else None,
            "tiny_missed": int(wt[~self.alarm].sum()) if self.alarm is not None else None,
            "normal_threshold_ties": int(wn[ties].sum()) if ties is not None else None,
            "threshold_ties": int(weights[ties].sum()) if ties is not None else None,
        }
        if self.correct is not None:
            invalid = sum(int(weight) for row, weight in zip(self.rows, weights) if row["answer"] is None)
            result["counts"].update(correct=int(weights[self.correct].sum()), invalid=invalid)
            result["invalid_rate"] = _ratio(invalid, positives + normals)
        return result


def group_counts(rows):
    """Count unique groups in each image subset and bootstrap stratum."""
    max_area = defaultdict(float)
    for row in rows:
        width, height, pixels = (row[key] for key in ("width", "height", "mask_pixels"))
        if width <= 0 or height <= 0 or not 0 <= pixels <= width * height:
            raise ValueError(f"invalid original mask area: {row['id']}")
        area = pixels / (width * height)
        if row["label"] != int(area > 0) or row["tiny"] != (0 < area < 0.0025):
            raise ValueError(f"label or tiny flag disagrees with mask area: {row['id']}")
        max_area[row["group"]] = max(max_area[row["group"]], area)
    strata = {
        group: "normal" if area == 0 else "tiny" if area < 0.0025 else "other"
        for group, area in max_area.items()
    }
    return {
        "groups": len(strata),
        "normal_groups": len({row["group"] for row in rows if row["label"] == 0}),
        "tiny_groups": len({row["group"] for row in rows if row["tiny"]}),
        "positive_groups": len({row["group"] for row in rows if row["label"] == 1}),
        "strata": dict(Counter(strata.values())),
        "assignments": strata,
    }


def summarize(rows, calibration):
    rows = list(rows_by_id(rows).values())
    metrics = ImageMetrics(rows, calibration).compute()
    metrics["groups"] = group_counts(rows)
    lights = defaultdict(list)
    for row in rows:
        lights[row["lighting"]].append(row)
    metrics["by_lighting"] = {
        str(light): ImageMetrics(subset, calibration).compute()
        for light, subset in lights.items()
    }
    pooled = defaultdict(list)
    for row in rows:
        pooled["standard" if row["lighting"] == "standard" else "nonstandard"].append(row)
    metrics["by_lighting_group"] = {
        light: ImageMetrics(subset, calibration).compute() for light, subset in pooled.items()
    }
    return metrics
