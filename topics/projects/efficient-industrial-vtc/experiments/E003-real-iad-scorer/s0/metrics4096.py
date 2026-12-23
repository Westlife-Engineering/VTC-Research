"""CPU metrics for S0's frozen 24×24 design cohort."""
from __future__ import annotations

from fractions import Fraction

import torch

from .capture import TRAIN_GRID
from .geometry import WIDTH
from .manifest import ELIGIBLE


BUDGETS = (72, 192)
_QUANTILES = {"min": 0., "p25": .25, "p50": .5, "p75": .75,
              "p90": .9, "p95": .95, "p99": .99, "max": 1.}


def _is_tensor(tensor, dtype, shape):
    return (isinstance(tensor, torch.Tensor) and tensor.dtype == dtype
            and tensor.device.type == "cpu" and tensor.shape == shape)


def _targets(coverage, categories, visibility):
    n = len(categories)
    if n == 0 or not _is_tensor(coverage, torch.float32, (n, TRAIN_GRID.n)):
        raise ValueError("expected nonempty CPU FP32 coverage on the 24×24 grid")
    if any(not isinstance(name, str) or not name.strip() or name != name.strip() for name in categories):
        raise ValueError("expected a nonempty category name per image")
    if len(visibility) != n or any(state not in ELIGIBLE for state in visibility):
        raise ValueError("expected a reviewed visibility state per image")
    if not torch.isfinite(coverage).all() or ((coverage < 0) | (coverage > 1)).any():
        raise ValueError("expected finite coverage in [0, 1]")
    positive = coverage > 0
    visible = torch.tensor([state == "visible" for state in visibility])
    if not torch.equal(positive.any(dim=1), visible):
        raise ValueError("positive coverage contradicts image visibility")
    return positive


def _check_rows(rows, n):
    if not _is_tensor(rows, torch.bfloat16, (n, TRAIN_GRID.n, WIDTH)):
        raise ValueError("expected CPU BF16 merger rows for the same design images")


def _check_scores(scores, shape):
    if not _is_tensor(scores, torch.float32, shape) or not torch.isfinite(scores).all():
        raise ValueError("expected finite CPU FP32 scores for each merger row")


def _cell_metrics(scores, positive):
    """Pool cells across the cohort and evaluate at distinct score thresholds."""
    n_pos = int(positive.sum())
    n_neg = positive.numel() - n_pos
    ap = auroc = None
    if n_pos and n_neg:
        sorted_scores, order = scores.flatten().sort(descending=True, stable=True)
        boundaries = (sorted_scores[1:] != sorted_scores[:-1]).nonzero(as_tuple=True)[0]
        ends = torch.cat((boundaries, torch.tensor([len(order) - 1])))
        true_pos = positive.flatten()[order].cumsum(0)[ends].double()
        false_pos = (ends + 1).double() - true_pos
        prior_tp = torch.cat((true_pos.new_zeros(1), true_pos[:-1]))
        prior_fp = torch.cat((false_pos.new_zeros(1), false_pos[:-1]))
        ap = float(((true_pos - prior_tp) * (true_pos / (true_pos + false_pos))).sum() / n_pos)
        auroc = float(((false_pos - prior_fp) * (true_pos + prior_tp)).sum() / (2 * n_pos * n_neg))
    elif n_pos:
        ap = 1.0
    return {
        "average_precision": ap,
        "auroc": auroc,
        "positive_cells": n_pos,
        "negative_cells": n_neg,
    }


def _max_distribution(maxima, visibility, state):
    values = maxima[[entry == state for entry in visibility]].double()
    if len(values) == 0:
        return {"n": 0, "mean": None, **dict.fromkeys(_QUANTILES)}
    probabilities = values.new_tensor(list(_QUANTILES.values()))
    quantiles = torch.quantile(values, probabilities).tolist()
    return {"n": len(values), "mean": float(values.mean()), **dict(zip(_QUANTILES, quantiles, strict=True))}


def _continuous_metrics(scores, positive, visibility):
    maxima = scores.amax(dim=1)
    return {
        "cell": _cell_metrics(scores, positive),
        "normal_max": _max_distribution(maxima, visibility, "normal"),
        "invisible_max": _max_distribution(maxima, visibility, "invisible"),
    }


def _ranked_counts(scores, positive):
    order = torch.argsort(scores, dim=1, descending=True, stable=True)
    ranked = positive.gather(1, order[:, :max(BUDGETS)])
    return {k: ranked[:, :k].sum(dim=1).tolist() for k in BUDGETS}


def _uniform_counts(positive):
    # E001 ivt/route.py::uniform uses the smallest exact rectangle for these K.
    indices = {}
    for k in BUDGETS:
        h, w = TRAIN_GRID.h, TRAIN_GRID.w
        n_rows = k // w
        row_centers = ((2 * torch.arange(n_rows) + 1) * h) // (2 * n_rows)
        indices[k] = (row_centers[:, None] * w + torch.arange(w)).flatten()
    return {k: positive[:, idx].sum(dim=1).tolist() for k, idx in indices.items()}


def _retention(counts, total, categories):
    visible = {category: [] for category in sorted(set(categories))}
    for index, (category, defect_cells) in enumerate(zip(categories, total, strict=True)):
        if defect_cells:
            visible[category].append(index)

    retention = {}
    macro_recalls = []
    for k in BUDGETS:
        hits, recalls = [], []
        by_category = {}
        for category, indices in visible.items():
            n = len(indices)
            if n:
                hit = Fraction(sum(counts[k][i] > 0 for i in indices), n)
                recall = sum(Fraction(counts[k][i], total[i]) for i in indices) / n
                hits.append(hit)
                recalls.append(recall)
                by_category[category] = {
                    "visible_n": n, "hit_rate": float(hit), "defect_cell_recall": float(recall),
                }
            else:
                by_category[category] = {"visible_n": 0, "hit_rate": None, "defect_cell_recall": None}
        macro_recall = sum(recalls) / len(recalls) if recalls else None
        macro_recalls.append(macro_recall)
        retention[str(k)] = {
            "visible_n": sum(map(len, visible.values())),
            "effective_categories": len(recalls),
            "macro_hit_rate": float(sum(hits) / len(hits)) if hits else None,
            "macro_defect_cell_recall": float(macro_recall) if macro_recall is not None else None,
            "by_category": by_category,
        }
    selection_score = float(sum(macro_recalls) / len(BUDGETS)) if macro_recalls[0] is not None else None
    return retention, selection_score


@torch.no_grad()
def evaluate(logits, rows, coverage, categories, visibility):
    """Summarize one epoch. The caller enforces cohort identity and epoch tie-breaking."""
    positive = _targets(coverage, categories, visibility)
    _check_rows(rows, len(positive))
    _check_scores(logits, positive.shape)
    retention, selection_score = _retention(_ranked_counts(logits, positive), positive.sum(1).tolist(), categories)
    return {
        **_continuous_metrics(logits, positive, visibility),
        "retention": retention,
        "selection_score": selection_score,
    }


@torch.no_grad()
def baselines(rows, coverage, categories, visibility):
    """Compute the two frozen-design references a single time for a given cohort."""
    positive = _targets(coverage, categories, visibility)
    _check_rows(rows, len(positive))
    # Match E001's FP32 L2 calculation without converting the whole cache to FP32.
    scores = torch.cat([chunk.float().norm(dim=-1) for chunk in rows.split(8)])
    _check_scores(scores, positive.shape)
    total = positive.sum(1).tolist()
    uniform, _ = _retention(_uniform_counts(positive), total, categories)
    norm, _ = _retention(_ranked_counts(scores, positive), total, categories)
    return {
        "uniform": {"retention": uniform},
        "token_norm": {**_continuous_metrics(scores, positive, visibility), "retention": norm},
    }


@torch.no_grad()
def per_view_counts(logits, coverage, categories, visibility):
    """Return ordered integer evidence to join with frozen view and object IDs locally."""
    positive = _targets(coverage, categories, visibility)
    _check_scores(logits, positive.shape)
    counts = _ranked_counts(logits, positive)
    return [
        {
            "category": category,
            "visibility": state,
            "defect_cells": total,
            "retained_defect_cells": {str(k): counts[k][i] for k in BUDGETS},
        }
        for i, (category, state, total) in enumerate(zip(categories, visibility, positive.sum(1).tolist(), strict=True))
    ]
