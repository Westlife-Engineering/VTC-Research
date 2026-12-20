"""Recompute formal S0 readouts and assemble shareable aggregate tables."""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
import math

import numpy as np
import torch

from blocks import HEADS
from s0.head import mask_loss
from s0.metrics4096 import (
    BUDGETS, _check_scores, _continuous_metrics, _ranked_counts, _retention, _targets, _uniform_counts,
)

from .pairing import DRAWS, SEED, draw_scope, paired_rows, retention_rows
from .sources import read_logits


BASELINES = ("uniform", "token_norm")
ROLES = ("epoch_8", "epoch_20", "primary_best", "cumulative_best", "common_last")


def _check_metrics(actual, recorded, where, *, relative=1e-12, absolute=1e-12):
    if isinstance(actual, dict):
        if isinstance(recorded, dict) and actual.keys() == recorded.keys():
            for name in actual:
                _check_metrics(actual[name], recorded[name], f"{where}/{name}", relative=relative, absolute=absolute)
            return
    elif isinstance(actual, float):
        if type(recorded) in (int, float) and math.isclose(actual, recorded, rel_tol=relative, abs_tol=absolute):
            return
    elif type(actual) is type(recorded) and actual == recorded:
        return
    raise ValueError(f"recomputed metric disagrees with certified result at {where}")


def _measure(scores, positive, total, cohort):
    _check_scores(scores, positive.shape)
    counts = _ranked_counts(scores, positive)
    retention, selection = _retention(counts, total, cohort.split.categories)
    metrics = {
        **_continuous_metrics(scores, positive, cohort.split.visibility),
        "retention": retention, "selection_score": selection,
    }
    return metrics, counts


def _candidate(block, record):
    return {
        "directory": str(block.directory), "run_sha256": block.hashes["run"],
        "epoch": record["epoch"], "model": record["model"],
        "selection_score": record["validation"]["metrics"]["selection_score"],
    }


def _memory(prefix, record):
    return {f"{prefix}_{key}": record[key] for key in ("peak_allocated_bytes", "peak_reserved_bytes")}


def _block_stats(end, head, block, trend):
    summary = block.summary
    validations = [row["validation"] for row in summary["epochs"]]
    run = block.run
    census = run["training_census"]
    return {
        "head": head, "end_epoch": end, "updates": summary["updates"], "images_processed": summary["images_processed"],
        "train_seconds": summary["train_seconds"], "train_images_per_second": summary["train_images_per_second"],
        **_memory("train", summary["train_memory"]),
        "validation_count": len(validations),
        "validation_inference_seconds": math.fsum(row["inference_seconds"] for row in validations),
        "validation_cpu_metrics_seconds": math.fsum(row["metrics_seconds"] for row in validations),
        **{f"validation_{key}": max(row[key] for row in validations)
           for key in ("peak_allocated_bytes", "peak_reserved_bytes")},
        "replay_count": len(block.replay_events),
        "replay_inference_seconds": math.fsum(row["inference_seconds"] for row in block.replay_events),
        "replay_cpu_metrics_seconds": math.fsum(row["metrics_seconds"] for row in block.replay_events),
        "baseline_cpu_seconds": block.baselines["seconds"],
        **block.event_diagnostics,
        "positive_weight": run["positive_weight"], "positive_cells": census["positive_cells"],
        "negative_cells": census["negative_cells"], "parameters": run["parameters"],
        "linear_macs_per_view": run["linear_macs_per_view"], "first_update_loss": summary["first_loss"],
        "last_update_loss": summary["last_loss"], "max_preclip_gradient_norm": summary["max_preclip_gradient_norm"],
        "prior_five_epoch_bce": trend["before"], "last_five_epoch_bce": trend["after"],
        "relative_bce_drop": trend["relative_drop"], "head_trigger": trend["trigger"],
    }


def _totals(head, rows):
    sums = (
        "updates", "images_processed", "train_seconds", "validation_count", "validation_inference_seconds",
        "validation_cpu_metrics_seconds", "replay_count", "replay_inference_seconds", "replay_cpu_metrics_seconds",
        "baseline_cpu_seconds", "invocation_count", "logged_update_failures", "missing_epoch_events",
        "invocation_train_cache_seconds", "invocation_design_cache_seconds",
    )
    peaks = (
        "train_peak_allocated_bytes", "train_peak_reserved_bytes", "validation_peak_allocated_bytes",
        "validation_peak_reserved_bytes", "max_preclip_gradient_norm",
    )
    output = {"head": head, "end_epoch": rows[-1]["end_epoch"], "blocks": len(rows)}
    output.update({field: sum(row[field] for row in rows) for field in sums})
    output.update({field: max(row[field] for row in rows) for field in peaks})
    output["train_images_per_second"] = output["images_processed"] / output["train_seconds"]
    return output


def _record_metrics(tables, method, epoch, metrics, block_end=None, validation=None):
    if "cell" in metrics:
        row = {"method": method, "epoch": epoch, "block_end": block_end, **metrics["cell"]}
        row["selection_score"] = metrics.get("selection_score")
        row["validation_bce"] = None
        row["inference_seconds"] = row["cpu_metrics_seconds"] = row["inference_images_per_second"] = None
        row.update({"validation_peak_allocated_bytes": None, "validation_peak_reserved_bytes": None})
        row["logits_sha256"] = None
        if validation is not None:
            row.update(
                validation_bce=validation["loss"], inference_seconds=validation["inference_seconds"],
                cpu_metrics_seconds=validation["metrics_seconds"],
                inference_images_per_second=validation["inference_images_per_second"],
                **_memory("validation", validation), logits_sha256=validation["logits_sha256"],
            )
        tables["validation"].append(row)
        for state, key in (("normal", "normal_max"), ("invisible", "invisible_max")):
            tables["image_maxima"].append({
                "method": method, "epoch": epoch, "state": state,
                "score_unit": "l2_norm" if method == "token_norm" else "logit", **metrics[key],
            })


def _roles(chain):
    roles = {}
    for head in HEADS:
        first = chain[0][1][head]
        main_records = first.summary["epochs"]
        primary = max(main_records, key=lambda row: (row["validation"]["metrics"]["selection_score"], -row["epoch"]))
        primary_best = _candidate(first, primary)
        selection = primary_best
        replay = first.summary["replayed_epochs"]
        if (
            first.summary["best"] != primary["epoch"] or first.summary["reference"] != 8 or first.summary["last"] != 20
            or any(replay.get(str(row["epoch"])) != row["validation"]["logits_sha256"]
                   for row in (main_records[7], primary, main_records[-1]))
        ):
            raise ValueError(f"{head} primary epoch selection or replay disagrees with locked rules")
        for receipt, block in chain[1:]:
            extension = block[head]
            candidate = _candidate(extension, extension.summary["epochs"][0])
            if candidate["selection_score"] > selection["selection_score"]:
                selection = candidate
            if extension.summary["primary_best"] != primary_best or extension.summary["extended_best"] != selection:
                raise ValueError(f"{head} cumulative best disagrees with locked rules at {receipt['epoch']}")
        roles[head] = dict(zip(ROLES, (8, 20, primary["epoch"], selection["epoch"], chain[-1][0]["epoch"]), strict=True))
    return roles


def _contrasts(roles):
    for role in ROLES:
        chosen = [(head, roles[head][role]) for head in HEADS]
        for left, right in combinations(chosen, 2):
            yield role, left, right
        for left in chosen:
            for baseline in BASELINES:
                yield role, left, (baseline, None)
    yield "fixed_baselines", ("token_norm", None), ("uniform", None)
    for head in HEADS:
        for left, right in (("epoch_20", "epoch_8"), ("common_last", "epoch_20"),
                            ("cumulative_best", "primary_best"), ("cumulative_best", "common_last")):
            yield f"{left}_vs_{right}", (head, roles[head][left]), (head, roles[head][right])


def _record_retention(tables, scopes, all_counts, total):
    for (method, epoch), budgets in all_counts.items():
        for scope in scopes:
            for k in BUDGETS:
                for row in retention_rows(scope, budgets[k], total):
                    level = "macro" if row["category"] is None else "category"
                    tables[f"retention_{level}"].append(
                        {"scope": scope.name, "method": method, "epoch": epoch, "budget": k, **row}
                    )


@torch.no_grad()
def analyse(cohort, chain):
    tables = defaultdict(list)
    split = cohort.split
    positive = _targets(split.coverage, split.categories, split.visibility)
    total_list = positive.sum(1).tolist()
    total = np.array(total_list, dtype=np.int64)
    baseline_uniform = _uniform_counts(positive)
    norm_scores = torch.cat([chunk.float().norm(dim=-1) for chunk in split.rows.split(8)])
    norm_metrics, baseline_norm = _measure(norm_scores, positive, total_list, cohort)
    baselines = {
        "uniform": {"retention": _retention(baseline_uniform, total_list, split.categories)[0]},
        "token_norm": {key: value for key, value in norm_metrics.items() if key != "selection_score"},
    }
    all_counts = {("uniform", None): baseline_uniform, ("token_norm", None): baseline_norm}
    _record_metrics(tables, "token_norm", None, baselines["token_norm"])
    for receipt, heads in chain:
        end = receipt["epoch"]
        tables["decisions"].append({key: receipt[key] for key in ("epoch", "relative_threshold", "extend", "next_epoch")})
        for head in HEADS:
            block = heads[head]
            _check_metrics(baselines, block.baselines["metrics"], f"{head}/{end}/baselines")
            for row in block.summary["train_epochs"]:
                tables["training"].append({
                    "head": head, "block_end": end, **{key: value for key, value in row.items() if key != "train_memory"},
                    **_memory("train", row["train_memory"]),
                })
            weight = block.run["positive_weight"]
            for record in block.summary["epochs"]:
                epoch = record["epoch"]
                validation = record["validation"]
                logits = read_logits(block, record, positive.shape)
                metrics, count = _measure(logits, positive, total_list, cohort)
                _check_metrics(metrics, validation["metrics"], f"{head}/{epoch}/metrics")
                loss = float(mask_loss(logits, split.coverage, weight))
                _check_metrics(loss, validation["loss"], f"{head}/{epoch}/loss", relative=1e-6, absolute=1e-7)
                _record_metrics(tables, head, epoch, metrics, end, validation)
                all_counts[head, epoch] = count
            tables["block_resources"].append(_block_stats(end, head, block, receipt["heads"][head]))
    for head in HEADS:
        tables["total_resources"].append(_totals(head, [row for row in tables["block_resources"] if row["head"] == head]))
    all_counts = {key: {k: np.array(counts, dtype=np.int64) for k, counts in value.items()}
                  for key, value in all_counts.items()}
    roles = _roles(chain)
    scopes = [
        draw_scope("visible", split.categories, cohort.objects, total > 0),
        draw_scope("tiny_visible", split.categories, cohort.objects, cohort.tiny),
    ]
    _record_retention(tables, scopes, all_counts, total)
    validation = {(row["method"], row["epoch"]): row for row in tables["validation"]}
    retention = {(row["scope"], row["method"], row["epoch"], row["budget"]): row for row in tables["retention_macro"]}
    for role in ROLES:
        for method in (*BASELINES, *HEADS):
            epoch = roles[method][role] if method in roles else None
            metric = validation.get((method, epoch), {})
            for scope in scopes:
                for k in BUDGETS:
                    tables["selections"].append({
                        "role": role, "method": method, "epoch": epoch, "scope": scope.name, "budget": k,
                        **{key: metric.get(key) for key in ("validation_bce", "average_precision", "auroc", "selection_score")},
                        **{key: retention[scope.name, method, epoch, k][key] for key in
                           ("visible_n", "object_n", "effective_categories", "hit_rate", "defect_cell_recall")},
                    })
    for label, left, right in _contrasts(roles):
        for scope in scopes:
            for k in BUDGETS:
                for row in paired_rows(scope, all_counts[left][k], all_counts[right][k], total):
                    level = "macro" if row["category"] is None else "category"
                    tables[f"paired_{level}_{scope.name}"].append({
                        "comparison": label, "scope": scope.name, "budget": k, "left_method": left[0],
                        "left_epoch": left[1], "right_method": right[0], "right_epoch": right[1],
                        "bootstrap_draws": DRAWS if row["effective_categories"] else 0,
                        **row,
                    })
    return dict(tables), {
        "checkpoint_epochs": roles, "bootstrap": {"draws": DRAWS, "seed": SEED, "interval": "95% percentile"},
        "blocks": {str(receipt["epoch"]): {head: heads[head].hashes for head in HEADS} for receipt, heads in chain},
    }
