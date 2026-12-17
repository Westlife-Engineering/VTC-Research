"""Tables and frozen E006 comparisons for image-level statistics."""

import csv
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from stats_bootstrap6 import METRICS, intervals


EPSILON = 1e-6
FP_ALLOWANCE = 9
AUROC_ALLOWANCE = .005
QUALITY_COUNTS = ("normal", "positive", "micro", "high_texture_n", "high_texture_fp",
                  "auroc_products", "ap_products", "micro_tp_at_05", "tp_at_05")
PAIR_COLUMNS = ("dataset", "left", "right", "status", "reason") + tuple(
    f"{metric}_{suffix}" for metric in METRICS for suffix in ("delta", "low", "high", "valid")
)
GATE_COLUMNS = tuple(
    f"{baseline}_{field}" for baseline in ("st", "an") for field in (
        "micro_tp_delta", "fp_delta", "auroc_delta", "micro_pass", "fp_pass", "auroc_pass", "pass"
    )
)
TABLE_COLUMNS = {
    "analysis": ("dataset", "calibration_sha256", "cal_input_sha256", "test_input_sha256",
                 "repetitions", "seed", "confidence", "n_cal", "n_test", "products", "arms",
                 "available_arms", "comparison_direction"),
    "thresholds": ("dataset", "category", "arm", "status", "reason", "n", "rank", "cutoff",
                   "ties", "ties_rate", "false_positives", "fpr"),
    "availability": ("dataset", "arm", "status", "reason", "missing_phase"),
    "quality": ("dataset", "category", "arm", *QUALITY_COUNTS, *METRICS),
    "arm_intervals": ("dataset", "category", "arm", "metric", "point", "low", "high", "valid"),
    "paired_intervals": PAIR_COLUMNS,
    "product_paired_intervals": ("category", *PAIR_COLUMNS),
    "all_pair_intervals": PAIR_COLUMNS,
    "interpolation": ("dataset", "category", "arm", "normal", "positive", "micro", "cutoff",
                      "strict_fp", "tied_normal", "tie_fraction", "expected_fp", "target_fpr",
                      "expected_tp", "expected_micro_tp", "recall_at_05", "micro_at_05"),
    "threshold_sensitivity": ("dataset", "category", "phase", "arm", "subset", "n",
                              "cutoff", "epsilon", "within_below", "ties", "within_above", "at_or_beyond_epsilon",
                              "alarms_lower", "alarms_exact", "alarms_upper"),
    "transitions": ("dataset", "left", "right", "subset", "status", "reason", "n",
                    "both_alarm", "left_only_alarm", "right_only_alarm", "neither_alarm",
                    "alarm_delta", "rescued", "lost", "net_correct"),
    "leave_one_product": ("dataset", "omitted", "arm", "normal", "positive", "micro", *METRICS),
    "screening": ("dataset", "omitted", "arm", "family", "role", "status", "reason",
                  *GATE_COLUMNS),
    "stability": ("dataset", "axis", "members_in_order", "new_members_in_order", "evaluated",
                  "pass_count", "pass_ids", "pass_pairs", "isolated_ids", "missing_ids"),
}


def table_rows():
    return {name: [] for name in TABLE_COLUMNS}


def _atomic_write(path, writer, immutable):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                                     prefix=f".{path.name}.", delete=False) as handle:
        scratch = Path(handle.name)
        try:
            writer(handle)
            handle.close()
            if immutable:
                try:
                    os.link(scratch, path)
                except FileExistsError:
                    if scratch.read_bytes() != path.read_bytes():
                        raise
            else:
                os.replace(scratch, path)
        finally:
            scratch.unlink(missing_ok=True)


def write_csv_atomic(path, rows, columns, *, immutable=False):
    def write(handle):
        writer = csv.DictWriter(handle, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    _atomic_write(path, write, immutable)


def write_json_atomic(path, obj, *, immutable=False):
    def write(handle):
        json.dump(obj, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    _atomic_write(path, write, immutable)


def _number(value):
    return float(value) if np.isfinite(value) else None


def _divide(num, den):
    return num / den if den else None


def append_quality(tables, dataset, category, arms, estimates, products, alarms, textured):
    micro, normal, positive = np.sum([part.totals[0] for part in products], axis=0)
    rank_n = np.sum([np.isfinite(part.auroc[0]) for part in products], axis=0)
    ap_n = np.sum([np.isfinite(part.ap[0]) for part in products], axis=0)
    expected = np.stack([part.counts[0, :, 3:] for part in products])
    expected_sum = np.nansum(expected, axis=0)
    expected_sum[~np.isfinite(expected).any(axis=0)] = np.nan
    for index, arm in enumerate(arms):
        metrics = {metric: _number(values[0, index]) for metric, values in estimates.items()}
        for metric in ("micro_tp", "fp", "tp"):
            metrics[metric] = int(metrics[metric])
        tables["quality"].append(dict(
            dataset=dataset, category=category, arm=arm, normal=int(normal), positive=int(positive),
            micro=int(micro), high_texture_n=int(textured.sum()),
            high_texture_fp=int(alarms[textured, index].sum()),
            auroc_products=int(rank_n[index]), ap_products=int(ap_n[index]),
            micro_tp_at_05=_number(expected_sum[index, 0]), tp_at_05=_number(expected_sum[index, 1]),
            **metrics,
        ))


def append_uncertainty(out, dataset, category, arms, estimates):
    for metric in METRICS:
        values = estimates[metric]
        lower, upper, valid = intervals(values)
        out.extend(
            dict(dataset=dataset, category=category, arm=arm, metric=metric, point=_number(point),
                 low=_number(lo), high=_number(hi), valid=int(n))
            for arm, point, lo, hi, n in zip(arms, values[0], lower, upper, valid, strict=True)
        )


def append_sensitivity(out, dataset, category, phase, arms, matrix, labels, cuts):
    subsets = {"normal": labels == 0}
    if phase == "test":
        subsets.update(all=np.ones(len(labels), dtype=bool), positive=labels > 0,
                       micro=labels == 1, other_positive=labels == 2)
    for subset, keep in subsets.items():
        scores = matrix[keep]
        lower, upper = cuts - EPSILON, cuts + EPSILON
        delta = scores - cuts
        counts = np.array([
            ((-EPSILON < delta) & (delta < 0)).sum(axis=0), (delta == 0).sum(axis=0),
            ((0 < delta) & (delta < EPSILON)).sum(axis=0), (scores > lower).sum(axis=0),
            (delta > 0).sum(axis=0), (scores > upper).sum(axis=0),
        ]).T
        for arm, cutoff, values in zip(arms, cuts, counts, strict=True):
            low, ties, high, lower_alarms, exact_alarms, upper_alarms = map(int, values)
            out.append(dict(
                dataset=dataset, category=category, phase=phase, arm=arm, subset=subset,
                n=len(scores), cutoff=float(cutoff), epsilon=EPSILON,
                within_below=low, ties=ties, within_above=high,
                at_or_beyond_epsilon=len(scores) - low - ties - high, alarms_lower=lower_alarms,
                alarms_exact=exact_alarms, alarms_upper=upper_alarms,
            ))


def interpolation_rows(dataset, category, arms, matrix, labels):
    n_normal, n_positive, n_micro = (
        int(mask.sum()) for mask in (labels == 0, labels > 0, labels == 1)
    )
    for index, arm in enumerate(arms):
        row = dict(dataset=dataset, category=category, arm=arm, normal=n_normal,
                   positive=n_positive, micro=n_micro, target_fpr=.05)
        if not n_normal:
            yield row
            continue
        scores = matrix[:, index]
        normal = scores[labels == 0]
        rank = (95 * n_normal - 1) // 100
        threshold = np.partition(normal, rank)[rank]
        strict, tied = scores > threshold, scores == threshold
        fp = int(strict[labels == 0].sum())
        n_tied = int(tied[labels == 0].sum())
        alpha = (.05 * n_normal - fp) / n_tied
        expected = strict + alpha * tied
        tp = float(expected[labels > 0].sum())
        micro_tp = float(expected[labels == 1].sum())
        yield dict(row, cutoff=float(threshold), strict_fp=fp, tied_normal=n_tied, tie_fraction=alpha,
                   expected_fp=float(fp + alpha * n_tied), expected_tp=tp,
                   expected_micro_tp=micro_tp, recall_at_05=_divide(tp, n_positive),
                   micro_at_05=_divide(micro_tp, n_micro))


def append_sensitivity_totals(rows):
    totals = {}
    for row in rows:
        key = row["dataset"], row["phase"], row["arm"], row["subset"]
        if key not in totals:
            totals[key] = dict(row, category="ALL", cutoff=None)
            continue
        for col in ("n", "within_below", "ties", "within_above", "at_or_beyond_epsilon",
                    "alarms_lower", "alarms_exact", "alarms_upper"):
            totals[key][col] += row[col]
    rows.extend(totals.values())


def append_interpolation_totals(rows):
    by_arm = {}
    for row in rows:
        products = by_arm.setdefault((row["dataset"], row["arm"]), [])
        if row["normal"]:
            products.append(row)
    for (dataset, arm), products in by_arm.items():
        if not products:
            rows.append(dict(dataset=dataset, category="ALL", arm=arm, normal=0, target_fpr=.05))
            continue
        totals = {
            field: sum(sample[field] for sample in products)
            for field in ("normal", "positive", "micro", "strict_fp", "tied_normal",
                          "expected_fp", "expected_tp", "expected_micro_tp")
        }
        rows.append(dict(
            dataset=dataset, category="ALL", arm=arm, target_fpr=.05,
            recall_at_05=_divide(totals["expected_tp"], totals["positive"]),
            micro_at_05=_divide(totals["expected_micro_tp"], totals["micro"]), **totals,
        ))


def append_transitions(out, dataset, arms, pairs, missing, alarms, labels):
    arm_index = {arm: index for index, arm in enumerate(arms)}
    for subset, include in (("micro", labels == 1), ("positive", labels > 0), ("normal", labels == 0)):
        found = alarms[include].astype(np.int32)
        shared = found.T @ found
        n_alarm = found.sum(axis=0)
        n = len(found)
        for left, right in pairs:
            row = dict(dataset=dataset, left=left, right=right, subset=subset, n=n)
            reason = "; ".join(f"{arm}: {missing[arm]}" for arm in (left, right) if arm in missing)
            if reason:
                out.append(dict(row, status="missing", reason=reason))
                continue
            l, r = arm_index[left], arm_index[right]
            both = int(shared[l, r])
            left_only, right_only = int(n_alarm[l]) - both, int(n_alarm[r]) - both
            rescued, lost = (right_only, left_only) if subset == "normal" else (left_only, right_only)
            out.append(dict(
                row, status="available", reason="", both_alarm=both, left_only_alarm=left_only,
                right_only_alarm=right_only, neither_alarm=n - both - left_only - right_only,
                alarm_delta=left_only - right_only, rescued=rescued, lost=lost, net_correct=rescued - lost,
            ))


def comparisons(matrix, industrial, arms, focus):
    """Register the E006 plan contrasts with the variant at left."""
    available = set(arms)
    pairs = {}

    def add(left, *rights):
        for right in rights:
            if left in available and right in available and left != right:
                pairs.setdefault((left, right), None)

    new_controls = [row["id"] for row in matrix if row["role"] == "control" and row["source"] == "new"]
    new_controls.extend(row["id"] for row in industrial)
    for row in (*matrix, *industrial):
        arm = row["id"]
        add(arm, row["compare_to"])
        if row.get("role") in ("anchor", "sensitivity"):
            add(arm, "ST", "AN", "V", "AP192", "D")
            if row["role"] == "anchor" or arm in focus:
                add(arm, *new_controls)
        family = row.get("family")
        if family == "B_fixed":
            add(arm, "DY")
        if family == "B_local":
            add(arm, "ST", "B1", "B2", "B3", "B5", "DY", "KEEP_GRID")
        if family == "D3":
            add(arm, "KEEP_GRID")
        if family == "A3":
            add(arm, "A2_block_16")

    add("ST", "V")
    add("AN", "V")
    add("DY", "D", "V", "AN")
    add("A2_block_16", "AN16")
    add("A2_block_32", "A2_block_16")
    add("B_progress_power_mean025_0p5", "B4", "B2")
    add("B_progress_power_mean025_2", "B4", "B2")
    add("SETS_VLM", "AN")
    add("ADORE_SINGLE", "AN", "A3_mid_weight_0p5")
    add("ADORE_RANK", "AN", "A3_mid_weight_0p5")
    add("DINO192", "AN16", "AP192", "AnomalyDINO672")
    add("PC_MAP_1", "AN16", "AP192", "DINO192", "PatchCore224")
    add("PC_MAP_5", "AN16", "AP192", "DINO192")
    return list(pairs)


def screening_rows(dataset, omitted, estimates, arms, matrix, missing, *,
                   has_micro=True, has_normals=True):
    """Apply the prespecified VisA thresholds to each parameter setting."""
    if dataset != "VisA":
        return []
    active = {arm: index for index, arm in enumerate(arms)}
    registered = set(arms) | set(missing)
    output = []
    for config in matrix:
        arm = config["id"]
        if config["role"] not in ("anchor", "sensitivity") or arm not in registered:
            continue
        row = dict(dataset=dataset, omitted=omitted, arm=arm, family=config["family"],
                   role=config["role"], status="blocked", reason="")
        for baseline in ("ST", "AN"):
            if arm not in active or baseline not in active:
                continue
            left, right = active[arm], active[baseline]
            fp = int(estimates["fp"][0, left] - estimates["fp"][0, right])
            micro = int(estimates["micro_tp"][0, left] - estimates["micro_tp"][0, right])
            auc = _number(estimates["auroc"][0, left] - estimates["auroc"][0, right])
            # Limit roundoff at the inclusive AUROC boundary to a handful of FP64 ulps.
            auc_ok = auc is not None and auc >= -AUROC_ALLOWANCE - 4 * np.finfo(np.float64).eps
            prefix = baseline.lower()
            micro_pass = micro > 0 if has_micro else None
            fp_pass = fp <= FP_ALLOWANCE if has_normals else None
            row.update({f"{prefix}_micro_tp_delta": micro, f"{prefix}_fp_delta": fp,
                        f"{prefix}_auroc_delta": auc, f"{prefix}_micro_pass": micro_pass,
                        f"{prefix}_fp_pass": fp_pass, f"{prefix}_auroc_pass": auc_ok,
                        f"{prefix}_pass": micro_pass and fp_pass and auc_ok})
        absent = [name for name in (arm, "ST", "AN") if name not in active]
        if absent:
            row["reason"] = "; ".join(f"{name}: {missing.get(name, 'not supplied')}" for name in absent)
        elif not has_micro or not has_normals:
            row["reason"] = "empty micro or normal denominator"
        elif any(row[f"{name}_auroc_delta"] is None for name in ("st", "an")):
            row["reason"] = "undefined AUROC"
        else:
            row["status"] = "pass" if row["st_pass"] and row["an_pass"] else (
                "st_only" if row["st_pass"] else "fail"
            )
        output.append(row)
    return output


def stability_rows(dataset, gate, matrix):
    """Identify consecutive prespecified new settings that pass both comparisons."""
    if dataset != "VisA":
        return []
    status = {row["arm"]: row["status"] for row in gate}
    axes = {}
    for config in matrix:
        if config["role"] not in ("anchor", "sensitivity"):
            continue
        axis = config["family"]
        if axis == "B_progress":
            axis += "_" + config["parameter"]
        axes.setdefault(axis, []).append(config["id"])
    axes["B_progress_power_mean025"].insert(1, "B4")
    endpoints = {"B_fixed": ("ST", "DY"), "D2": ("ST", None), "D3": (None, "AN"),
                 "A1": ("ST", None), "A3": ("ST", "A2_block_16")}
    for axis, arms in axes.items():
        if not any(arm in status for arm in arms):
            continue
        low, high = endpoints.get(axis, (None, None))
        full = [arm for arm in (low, *arms, high) if arm is not None]
        passes = [arm for arm in arms if status.get(arm) == "pass"]
        adjacent = [(left, right) for left, right in zip(arms, arms[1:])
                    if left in passes and right in passes]
        in_pair = {arm for pair in adjacent for arm in pair}
        yield dict(
            dataset=dataset, axis=axis, members_in_order="|".join(full),
            new_members_in_order="|".join(arms), evaluated=sum(
                status.get(arm) in ("pass", "st_only", "fail") for arm in arms
            ), pass_count=len(passes), pass_ids="|".join(passes),
            pass_pairs="|".join(f"{left}+{right}" for left, right in adjacent),
            isolated_ids="|".join(arm for arm in passes if arm not in in_pair),
            missing_ids="|".join(arm for arm in arms if status.get(arm) in (None, "blocked")),
        )
