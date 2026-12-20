"""Reconstruct measured development curves from the frozen S0 validation logits on CPU."""
from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from analysis4096.sources import load_chain, read_logits
from blocks import HEADS
from s0.records import canonical, sha_file
from val_sensitivity import OBSERVED_EPOCHS

FINAL = "1c7644a088b819288b5350810f60edbe68c4a705fa7aa93efb1510682b893e67"
DATA = "3635c7f0c9255b3b1e0087c3b65d452e2e3b167b0387df11bfd7a6947b6a9abf"
ROOT = Path(__file__).resolve().parent
BASE = ROOT / "results"
INPUTS = ("s0/validation.csv", "s0/training.csv", "s0/retention_macro.csv",
          "validation-sensitivity/losses.csv", "validation-sensitivity/minimum_frequencies.csv")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def index(path, *names):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    result = {tuple(r[k] for k in names): r for r in rows}
    check(len(result) == len(rows), f"duplicate observations in {path}")
    return result


def metrics(logits, target):
    """Ranking uses score-tie groups. Classification uses a fixed, uncalibrated cut."""
    x = np.asarray(logits)
    y = np.asarray(target)
    check(x.size and x.shape == y.shape and y.dtype == np.bool_ and np.isfinite(x).all(), "invalid scores")
    x, y = x.ravel(), y.ravel()
    n, pos = y.size, int(y.sum())
    check(0 < pos < n, "both labels required")
    neg = n - pos
    sort = np.argsort(-x.astype(float), kind="stable")
    ends = np.r_[np.nonzero(np.diff(x[sort]) != 0)[0], n-1]
    above = y[sort].cumsum()[ends].astype(float)
    wrong = ends + 1 - above
    gained = np.diff(np.r_[0., above])
    ties_neg = np.diff(np.r_[0., wrong])
    ap = float(np.dot(gained, above / (ends+1)) / pos)
    auc = float(np.dot(gained, neg - wrong + .5 * ties_neg) / (pos * neg))
    predicted = x > 0.
    tp = int((predicted & y).sum())
    fp = int((predicted & ~y).sum())
    return dict(n=n, positive=pos, tp=tp, fp=fp, tn=neg-fp, fn=pos-tp, equal=int((x == 0.).sum()),
                accuracy=(tp+neg-fp)/n, sensitivity=tp/pos, specificity=(neg-fp)/neg,
                balanced_accuracy=.5*(tp/pos + (neg-fp)/neg), ap=ap, auroc=auc,
                all_negative_accuracy=neg/n)


def decompose(logits, target, weight):
    x = np.asarray(logits, dtype=float)
    check(target.dtype == np.bool_ and x.shape == target.shape and x.ndim == 2
          and np.isfinite(x).all() and math.isfinite(weight) and weight > 0, "invalid BCE inputs")
    pos = weight * np.logaddexp(0., -x[target])
    neg = np.logaddexp(0., x[~target])
    check(pos.size and neg.size, "both labels required")
    return dict(positive_bce_contribution=float(pos.sum()) / x.size,
                negative_bce_contribution=float(neg.sum()) / x.size,
                mean_weighted_positive_bce=float(pos.mean()), mean_negative_bce=float(neg.mean()))


def assess(cohort, chain):
    scores = index(BASE / INPUTS[0], "method", "epoch")
    train = index(BASE / INPUTS[1], "head", "epoch")
    retained = index(BASE / INPUTS[2], "method", "epoch", "scope", "budget")
    losses = index(BASE / INPUTS[3], "head", "epoch")
    target = cohort.split.coverage.numpy() > 0
    visible = np.asarray(cohort.split.visibility) == "visible"
    check(target.shape == (512, 576) and np.array_equal(target.any(axis=1), visible)
          and visible.sum() == 256 and target.sum() == 1778 and len(set(cohort.objects)) == 512,
          "unexpected development split")
    check(set(train) == {(h, str(i)) for h in HEADS for i in range(1, 141)}, "missing a training epoch")
    rows = []
    for head in HEADS:
        epochs = []
        for decision, blocks in chain:
            block = blocks[head]
            weight = block.run["positive_weight"]
            check(weight == 20, "training positive weight changed")
            for item in block.summary["epochs"]:
                epoch = item["epoch"]
                epochs.append(epoch)
                key = head, str(epoch)
                raw = item["validation"]
                stored = scores[key]
                check(raw["logits_sha256"] == stored["logits_sha256"] == losses[key]["logits_sha256"]
                      and raw["loss"] == float(stored["validation_bce"])
                      and item["train_loss"] == float(train[key]["train_loss"])
                      and decision["epoch"] == int(stored["block_end"]), "curve lineage changed")
                logits = read_logits(block, item, target.shape).numpy()
                row = dict(head=head, epoch=epoch, train_bce=item["train_loss"], validation_bce=raw["loss"],
                           normal_bce=float(losses[key]["normal_bce"]), visible_bce=float(losses[key]["visible_bce"]),
                           weight=weight, logits_sha256=raw["logits_sha256"], summary_sha256=block.hashes["summary"])
                for unit, x, y in (("grid", logits, target), ("max", logits.max(1), visible)):
                    row.update({unit + "_" + k: v for k, v in metrics(x, y).items()})
                for name, column in (("auroc", "auroc"), ("ap", "average_precision")):
                    check(math.isclose(row["grid_" + name], float(stored[column]), rel_tol=0, abs_tol=1e-12),
                          "ranking differs from the original training evaluator")
                row.update(decompose(logits, target, weight))
                value = row["positive_bce_contribution"] + row["negative_bce_contribution"]
                check(math.isclose(value, row["validation_bce"], rel_tol=1e-6, abs_tol=1e-7)
                      and math.isclose(value, .5*(row["normal_bce"] + row["visible_bce"]), abs_tol=1e-12),
                      "weighted loss differs from frozen validation")
                for scope, prefix in (("visible", ""), ("tiny_visible", "tiny_")):
                    for budget in ("72", "192"):
                        original = retained[head, str(epoch), scope, budget]
                        check(int(original["visible_n"]) == (256 if not prefix else 163),
                              "unexpected retention slice size")
                        row[prefix+"hit_"+budget] = float(original["hit_rate"])
                        row[prefix+"recall_"+budget] = float(original["defect_cell_recall"])
                rows.append(row)
        check(tuple(epochs) == OBSERVED_EPOCHS, f"unexpected validation epochs for {head}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    check(not args.out.exists() and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "new CPU-only output required")
    torch.set_num_threads(2)
    inputs = {name: sha_file(BASE / name) for name in INPUTS}
    cohort, chain, proof = load_chain(args.runs.resolve(), FINAL, DATA)
    rows = assess(cohort, chain)
    check(inputs == {name: sha_file(BASE / name) for name in INPUTS}, "tables changed during validation")
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        out = Path(tmp) / "metrics"
        out.mkdir()
        table = out / "measured.csv"
        with table.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        evidence = {k: proof[k] for k in ("final_sha256", "data_lock_sha256", "protocol_sha256",
                     "controller_sha256", "training_code_sha256", "design_catalog_sha256",
                     "training_cache_sha256", "design_cache_sha256", "model_revision", "dataset_revision")}
        evidence.update(schema="S0-development-curves-v1", source=str(args.runs.resolve()),
                        provenance="local-measurement", inputs=inputs, rows=len(rows),
                        code=sha_file(Path(__file__)), table=sha_file(table), epochs=list(OBSERVED_EPOCHS),
                        threshold="logit > 0", image_score="maximum of all 576 logits",
                        AP="sum of precision times recall increment at distinct observed thresholds",
                        AUROC="probability of strict positive-negative order plus half a tie",
                        numpy=np.__version__, torch=torch.__version__)
        (out / "evidence.json").write_bytes(canonical(evidence))
        out.rename(args.out)
    print("verified", len(rows), sha_file(args.out / "evidence.json"))


if __name__ == "__main__":
    main()
