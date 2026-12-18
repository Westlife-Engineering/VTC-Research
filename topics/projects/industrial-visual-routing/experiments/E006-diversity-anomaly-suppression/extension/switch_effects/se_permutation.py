"""P24 matched-frequency gate permutations and single-product readout."""

from collections import defaultdict
from hashlib import sha256
import json
from operator import index

import numpy as np


def permutations(query, dataset, phase, product, reps=255, seed=42):
    """Return indices for H[perm], using the frozen query order within each group.

    Each size stratum independently shuffles whole groups. Within a stratum,
    the destination groups are ordered by first appearance in the query.
    """
    reps = index(reps)
    key = json.dumps(["P24", index(seed), dataset, product, phase], separators=(",", ":"))
    entropy = int.from_bytes(sha256(key.encode("utf-8")).digest(), "big")
    rng = np.random.Generator(np.random.PCG64(entropy))

    groups = defaultdict(list)
    n = 0
    for i, sample in enumerate(query):
        groups[sample["group_id"]].append(i)
        n += 1
    by_size = defaultdict(list)
    for rows in groups.values():
        by_size[len(rows)].append(rows)
    strata = [np.asarray(by_size[size], dtype=np.int64) for size in sorted(by_size)]
    result = np.empty((reps, n), dtype=np.int64)
    for perm in result:
        for rows in strata:
            perm[rows] = rows[rng.permutation(len(rows))]
    return result


def _rank_metrics(scores, micro, neg, pos):
    """P23 tie rules from transmission/thresholds.py, evaluated once per score row."""
    n_rows, n = scores.shape
    order = np.argsort(-scores, axis=1, kind="stable")
    ranked = np.take_along_axis(scores, order, axis=1)
    starts = np.column_stack((np.ones(n_rows, dtype=bool), ranked[:, 1:] != ranked[:, :-1]))
    blocks = starts.cumsum(axis=1) - 1 + np.arange(n_rows)[:, None] * n

    def counts(mask):
        return np.bincount(blocks[mask[order]], minlength=n_rows * n).reshape(n_rows, n)

    p, m, b = counts(pos), counts(micro), counts(neg)
    pc, mc, bc = p.cumsum(axis=1), m.cumsum(axis=1), b.cumsum(axis=1)
    n_neg, n_pos = np.count_nonzero(neg), np.count_nonzero(pos)
    auc = (p * (2 * (n_neg - bc) + b)).sum(axis=1) / (2.0 * n_pos * n_neg)
    ap = (p * (pc / (pc + bc))).sum(axis=1) / n_pos
    boundary = (np.arange(n_rows), (bc > n_neg // 20).argmax(axis=1))
    neg_before = bc[boundary] - b[boundary]
    micro_before = mc[boundary] - m[boundary]
    fraction = (0.05 * n_neg - neg_before) / b[boundary]
    micro_at_05 = micro_before + fraction * m[boundary]
    return np.column_stack((auc, ap, micro_at_05))


def evaluate(cal_lo, cal_hi, test_lo, test_hi, cal_gate, test_gate, labels, cal_perm, test_perm):
    """Read out both-side, calibration-only and test-only gate permutations.

    Output axes are arrangement, replicate, and metric. Metric order is
    micro_tp, fp, tp, auroc, ap, and micro_tp_at_05 (an interpolated count).
    The first seven inputs are aligned to their original query order and
    cal_perm and test_perm are per-phase index arrays from permutations().
    """
    cal_lo, cal_hi, test_lo, test_hi = (
        np.asarray(v, dtype=float) for v in (cal_lo, cal_hi, test_lo, test_hi)
    )
    cal_gate, test_gate, labels, cal_perm, test_perm = (
        np.asarray(v) for v in (cal_gate, test_gate, labels, cal_perm, test_perm)
    )
    if not (
        cal_lo.ndim == test_lo.ndim == 1
        and cal_lo.shape == cal_hi.shape == cal_gate.shape
        and test_lo.shape == test_hi.shape == test_gate.shape == labels.shape
        and cal_lo.size
        and all(np.isfinite(v).all() for v in (cal_lo, cal_hi, test_lo, test_hi))
        and all(np.isin(gate, (0, 1)).all() for gate in (cal_gate, test_gate))
        and np.isin(labels, (0, 1, 2)).all()
    ):
        raise ValueError("Invalid scores, gates, or labels")
    if not (
        cal_perm.ndim == test_perm.ndim == 2
        and cal_perm.shape[0] == test_perm.shape[0]
        and cal_perm.shape[1] == cal_lo.size and test_perm.shape[1] == test_lo.size
        and all(np.issubdtype(p.dtype, np.integer) for p in (cal_perm, test_perm))
    ):
        raise ValueError("Invalid permutation shape or dtype")

    micro, neg, pos = labels == 1, labels == 0, labels > 0
    if not (neg.any() and pos.any()):
        raise ValueError("Ranking requires normal and anomalous test rows")
    cutoff_index = (95 * cal_lo.size + 99) // 100 - 1
    observed_cut = np.partition(np.where(cal_gate, cal_hi, cal_lo), cutoff_index)[cutoff_index]
    shuffled_cal = np.where(cal_gate[cal_perm], cal_hi, cal_lo)
    shuffled_cuts = np.partition(shuffled_cal, cutoff_index, axis=1)[:, cutoff_index, None]

    observed_test = np.where(test_gate, test_hi, test_lo)[None, :]
    shuffled_test = np.where(test_gate[test_perm], test_hi, test_lo)
    shuffled_ranks = _rank_metrics(shuffled_test, micro, neg, pos)
    observed_ranks = _rank_metrics(observed_test, micro, neg, pos)
    result = np.empty((3, cal_perm.shape[0], 6), dtype=float)
    for output, scores, cuts, ranks in zip(
        result,
        (shuffled_test, observed_test, shuffled_test),
        (shuffled_cuts, shuffled_cuts, observed_cut),
        (shuffled_ranks, observed_ranks, shuffled_ranks),
        strict=True,
    ):
        alarm = scores > cuts
        output[:, :3] = np.column_stack([alarm[:, mask].sum(axis=1) for mask in (micro, neg, pos)])
        output[:, 3:] = ranks
    return result
