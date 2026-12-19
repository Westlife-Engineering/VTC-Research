"""Rank metrics in NumPy, with the definitions of scikit-learn's roc_auc_score and
average_precision_score (the functions E006 used). The model environment has no scikit-learn."""
from __future__ import annotations

import numpy as np


def average_ranks(scores):
    """One-based average ranks; tied scores share their rank."""
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    boundaries = np.flatnonzero(np.diff(sorted_scores)) + 1
    starts = np.r_[0, boundaries]
    stops = np.r_[boundaries, len(scores)]
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.repeat((starts + stops + 1) / 2.0, stops - starts)
    return ranks


def roc_auc_score(positive, scores):
    positive = np.asarray(positive, dtype=bool)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    assert n_pos and n_neg, "AUROC needs both classes"
    ranks = average_ranks(np.asarray(scores, dtype=np.float64))
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision_score(positive, scores):
    positive = np.asarray(positive, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-scores, kind="mergesort")
    scores, positive = scores[order], positive[order]
    assert positive.sum() > 0, "AP needs a positive example"
    threshold_idxs = np.r_[np.flatnonzero(np.diff(scores)), positive.size - 1]
    tps = np.cumsum(positive)[threshold_idxs]
    fps = 1 + threshold_idxs - tps
    precision = tps / (tps + fps)
    recall = tps / tps[-1]
    last_ind = int(np.searchsorted(tps, tps[-1]))
    sl = slice(last_ind, None, -1)
    precision, recall = np.r_[precision[sl], 1.0], np.r_[recall[sl], 0.0]
    return float(-np.sum(np.diff(recall) * precision[:-1]))
