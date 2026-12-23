"""Quantify the sensitivity of the observed S0 validation-loss minimum on CPU."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import torch

from analysis4096.__main__ import write_csv
from analysis4096.pairing import DRAWS, SEED, draw_scope
from analysis4096.report import _roles
from analysis4096.sources import load_chain, read_logits
from blocks import HEADS
from s0.manifest import is_digest
from s0.records import canonical, sha_file


STATES = ("normal", "visible")
OBSERVED_EPOCHS = (*range(1, 21), *range(30, 141, 10))
NEIGHBORS = (3, 5, 8, 20, 140)
WINDOWS = {
    "1-5": tuple(range(1, 6)),
    "6-10": tuple(range(6, 11)),
    "11-15": tuple(range(11, 16)),
    "16-20": tuple(range(16, 21)),
    "100-140-checkpoints": (100, 110, 120, 130, 140),
}
WIDTHS = (3, 5, 7)
ABS_TOL = 1e-7
REL_TOL = 1e-6


def image_bce(logits, target, positive_weight):
    """Evaluate binary weighted BCE in float64, with an equal-weight mean over each grid."""
    if (
        logits.ndim != 2 or logits.shape != target.shape or not logits.size
        or target.dtype != np.bool_ or not np.isfinite(logits).all()
        or not math.isfinite(positive_weight) or positive_weight <= 0
    ):
        raise ValueError("invalid validation logits, hard targets or positive weight")
    x = logits.astype(np.float64)
    cells = np.where(target, positive_weight * np.logaddexp(0, -x), np.logaddexp(0, x))
    return cells.mean(axis=1)


def bootstrap_scopes(categories, objects, visibility):
    """Resample each visibility slice within categories, retaining all views of an object."""
    membership = {}
    for category, obj, state in zip(categories, objects, visibility, strict=True):
        if state not in STATES or membership.setdefault(obj, (category, state)) != (category, state):
            raise ValueError("physical objects must belong to one category and visibility stratum")
    states = np.asarray(visibility)
    scopes = {
        state: draw_scope(state, categories, objects, states == state, seed=SEED + offset)
        for offset, state in enumerate(STATES)
    }
    if any(len(scope.strata) != len(scope.categories) for scope in scopes.values()):
        raise ValueError("each design category must cover both visibility states")
    return scopes


def bootstrap_curves(values, scopes):
    """Estimate image means and keep original stratum image shares in every draw."""
    result = {}
    counts = {}
    for state, scope in scopes.items():
        observed_total = np.zeros(values.shape[1])
        sampled_total = np.zeros((DRAWS, values.shape[1]))
        n = 0
        for stratum in scope.strata:
            losses = values[stratum.indices]
            weights = stratum.object_weights
            count = len(losses)
            observed_total += losses.sum(axis=0)
            sampled_total += (weights @ losses) * (count / weights.sum(axis=1, keepdims=True))
            n += count
        result[state] = observed_total / n, sampled_total / n
        counts[state] = n
    normal, visible = STATES
    ratio = counts[normal] / sum(counts.values())
    result["combined"] = tuple(
        ratio * x + (1 - ratio) * y for x, y in zip(result[normal], result[visible], strict=True)
    )
    return result


def smoothing_rows(epochs, values):
    """Smooth inside the dense first twenty epochs and report the full winning window."""
    first = values[:20]
    for width in WIDTHS:
        windows = np.lib.stride_tricks.sliding_window_view(first, width)
        for label, reduce in (("mean", np.mean), ("median", np.median)):
            smooth = reduce(windows, axis=1)
            start = int(np.argmin(smooth))
            yield dict(
                statistic=label, width=width, start_epoch=epochs[start], end_epoch=epochs[start + width - 1],
                center_epoch=epochs[start + width // 2], min_bce=float(smooth[start]),
            )


def contrast_rows(observed, sampled, epochs, epoch_best, recall_best):
    """Estimate changes as later/comparator minus reference, preserving per-object pairing."""
    index = {epoch: i for i, epoch in enumerate(epochs)}
    pairs = [
        ("checkpoint", f"epoch-{epoch}", (epoch,), f"epoch-{epoch_best}", (epoch_best,))
        for epoch in NEIGHBORS
    ]
    pairs.append(("old-recall-best", f"epoch-{recall_best}", (recall_best,), f"epoch-{epoch_best}", (epoch_best,)))
    pairs.extend(
        ("fixed-window", target, WINDOWS[target], base, WINDOWS[base])
        for base, target in combinations(WINDOWS, 2)
    )
    for kind, target, target_epochs, base, base_epochs in pairs:
        a, b = [index[e] for e in target_epochs], [index[e] for e in base_epochs]
        left, right = float(observed[a].mean()), float(observed[b].mean())
        delta = sampled[:, a].mean(axis=1) - sampled[:, b].mean(axis=1)
        lo, hi = np.quantile(delta, (0.025, 0.975))
        yield dict(
            comparison=kind, comparator=target, reference=base,
            comparator_epochs=" ".join(map(str, target_epochs)), reference_epochs=" ".join(map(str, base_epochs)),
            comparator_bce=left, reference_bce=right, delta=left - right, p025=float(lo), p975=float(hi),
        )


def minimum_rows(observed, sampled, epochs):
    """Return minimum-epoch frequencies for the full and equally spaced observation sets."""
    for candidate_set, n in (("all-observed", len(epochs)), ("epochs-1-20", 20)):
        counts = np.bincount(np.argmin(sampled[:, :n], axis=1), minlength=n)
        selected = int(np.argmin(observed[:n]))
        for j, epoch in enumerate(epochs[:n]):
            yield dict(
                candidate_set=candidate_set, epoch=epoch, observed_minimum=(j == selected),
                draw_count=int(counts[j]), draw_share=int(counts[j]) / len(sampled),
            )


def measure(cohort, chain, head):
    coverage = cohort.split.coverage.numpy()
    target = coverage > 0
    visibility = np.asarray(cohort.split.visibility)
    rows, losses = [], []
    for decision, heads in chain:
        block = heads[head]
        weight = block.run["positive_weight"]
        for record in block.summary["epochs"]:
            epoch = record["epoch"]
            val = record["validation"]
            logits = read_logits(block, record, target.shape).numpy()
            per_image = image_bce(logits, target, weight)
            losses.append(per_image)
            pooled = float(per_image.mean())
            error = pooled - val["loss"]
            if not math.isclose(pooled, val["loss"], rel_tol=REL_TOL, abs_tol=ABS_TOL):
                raise ValueError(f"float64 BCE disagrees with recorded BCE at {head}/{epoch}: {error:+.9g}")
            rows.append(dict(
                head=head, epoch=epoch, block_end=decision["epoch"], train_bce=record["train_loss"],
                combined_bce=pooled, normal_bce=float(per_image[visibility == "normal"].mean()),
                visible_bce=float(per_image[visibility == "visible"].mean()), recorded_bce=val["loss"],
                recomputed_minus_recorded=error, positive_weight=weight, logits_sha256=val["logits_sha256"],
                summary_sha256=block.hashes["summary"],
            ))
    if tuple(row["epoch"] for row in rows) != OBSERVED_EPOCHS:
        raise ValueError(f"unexpected, duplicate or missing checkpoints for {head}")
    return rows, np.stack(losses, axis=1)


def analyse(cohort, chain, terminal):
    roles = _roles(chain, terminal)
    scopes = bootstrap_scopes(cohort.split.categories, cohort.objects, cohort.split.visibility)
    tables = {name: [] for name in ("losses", "smoothing_minima", "paired_differences", "minimum_frequencies")}
    for head in HEADS:
        rows, values = measure(cohort, chain, head)
        tables["losses"].extend(rows)
        best = roles[head]["validation_best"]
        if min(rows, key=lambda row: (row["combined_bce"], row["epoch"]))["epoch"] != best:
            raise ValueError(f"recomputed combined minimum disagrees with certified selection for {head}")
        for state, (observed, sampled) in bootstrap_curves(values, scopes).items():
            prefix = dict(head=head, scope=state)
            tables["smoothing_minima"].extend(prefix | row for row in smoothing_rows(OBSERVED_EPOCHS, observed))
            tables["paired_differences"].extend(
                prefix | row for row in contrast_rows(observed, sampled, OBSERVED_EPOCHS, best,
                                                      roles[head]["cumulative_best"])
            )
            tables["minimum_frequencies"].extend(
                prefix | row for row in minimum_rows(observed, sampled, OBSERVED_EPOCHS)
            )
    return tables, roles


def publish(output, tables, evidence):
    output.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".val-sensitivity-", dir=output.parent) as temp:
        stage = Path(temp) / "report"
        stage.mkdir()
        for name, rows in tables.items():
            write_csv(stage, name, rows)
        evidence["outputs_sha256"] = {path.name: sha_file(path) for path in sorted(stage.iterdir())}
        (stage / "evidence.json").write_bytes(canonical(evidence))
        stage.rename(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--data-lock-sha256", required=True)
    parser.add_argument("--final-sha256", required=True)
    parser.add_argument("--name", default="val-sensitivity-v1")
    args = parser.parse_args(argv)
    if not all(is_digest(digest) for digest in (args.data_lock_sha256, args.final_sha256)):
        parser.error("provide independently pinned data lock and final SHA-256 digests")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.name):
        parser.error("provide a simple report directory name")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("set CUDA_VISIBLE_DEVICES='' for this CPU-only analysis")
    runs = args.runs.resolve(strict=True)
    output = runs / "tmp-reports" / args.name
    if output.parent.is_symlink() or output.exists() or output.is_symlink():
        parser.error("choose a new directory under a local tmp-reports directory")
    torch.set_num_threads(2)
    cohort, chain, provenance = load_chain(runs, args.final_sha256, args.data_lock_sha256)
    terminal = provenance["validation_final"]
    tables, roles = analyse(cohort, chain, terminal)
    root = Path(__file__).parent
    sources = ("val_sensitivity.py", "analysis4096/sources.py", "analysis4096/report.py",
               "analysis4096/pairing.py", "analysis4096/__main__.py")
    evidence = {
        **provenance,
        "schema": "e003-s0-validation-sensitivity-v1",
        "design_positive_cells": int(torch.count_nonzero(cohort.split.coverage)),
        "design_views_by_visibility": dict(Counter(cohort.split.visibility)),
        "design_objects": len(set(cohort.objects)),
        "design_categories": len(set(cohort.split.categories)),
        "checkpoint_roles": roles,
        "validation_epochs": OBSERVED_EPOCHS,
        "fixed_windows": WINDOWS,
        "smoothing_widths": WIDTHS,
        "bootstrap_draws": DRAWS,
        "bootstrap_seeds": {state: SEED + offset for offset, state in enumerate(STATES)},
        "bootstrap_unit": "physical object resampled within category x visibility with fixed image stratum shares",
        "bootstrap_interval": "pointwise percentile 2.5% and 97.5%, exploratory",
        "max_abs_bce_difference": max(abs(row["recomputed_minus_recorded"]) for row in tables["losses"]),
        "bce_match_abs_tol": ABS_TOL,
        "bce_match_rel_tol": REL_TOL,
        "source_sha256": {name: sha_file(root / name) for name in sources},
        "runtime": {"numpy": np.__version__, "torch": str(torch.__version__),
                    "torch_threads": torch.get_num_threads(), "cpu_affinity": sorted(os.sched_getaffinity(0))},
    }
    publish(output, tables, evidence)
    print(output)
    print("evidence.json SHA-256", sha_file(output / "evidence.json"))


if __name__ == "__main__":
    main()
