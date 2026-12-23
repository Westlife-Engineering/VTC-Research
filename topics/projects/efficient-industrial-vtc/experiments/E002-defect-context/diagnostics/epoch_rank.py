"""Secondary diagnostic for the 7B Yes-minus-No scores. Resample matched pairs together."""
from __future__ import annotations

import numpy as np

from ivt.estimates import cluster_counts
from .effects_reads import require


def ranking(scores, counts):
    """Rows of counts weight matched pairs. First column of scores is the visible view."""
    x = np.asarray(scores, dtype=float)
    w = np.asarray(counts, dtype=float)
    require(x.ndim == w.ndim == 2 and x.shape == (w.shape[1], 2) and w.shape[0] > 0
            and np.isfinite(x).all() and np.isfinite(w).all() and (w >= 0).all()
            and (w.sum(axis=1) > 0).all(), "invalid ranking inputs")
    flat = x.ravel()
    order = np.argsort(-flat, kind="stable")
    # A tied block is one operating point. Zero multiplicity blocks add no recall.
    starts = np.r_[0, np.nonzero(np.diff(flat[order]))[0] + 1]
    weighted = w[:, order // 2]
    pos = np.add.reduceat(weighted * ((order % 2) == 0), starts, axis=1)
    neg = np.add.reduceat(weighted * ((order % 2) == 1), starts, axis=1)
    running = np.cumsum(pos, axis=1)
    total = running + np.cumsum(neg, axis=1)
    precision = np.divide(running, total, out=np.zeros_like(running), where=total > 0)
    n = w.sum(1)
    wins = (x[:, 0] > x[:, 1]) + .5*(x[:, 0] == x[:, 1])
    return dict(auroc=((running - .5*pos)*neg).sum(1)/n**2, ap=(precision*pos).sum(1)/n,
                pair_order=w @ wins/n)


def paired(records, pair_ids, arms, threshold):
    require(len(pair_ids) == len(records) == len({r.group for r in records}) == len({r.view for r in records}),
            "duplicate or missing view/group")
    pairs = {}
    for r in records:
        require(r.status in ("visible", "normal") and r.view in pair_ids, "unknown view")
        group = pairs.setdefault(pair_ids[r.view], {})
        require(r.status not in group, "duplicate pair side")
        group[r.status] = r
    result = []
    for key, group in sorted(pairs.items()):
        require(set(group) == {"visible", "normal"}, "incomplete pair")
        a, b = group["visible"], group["normal"]
        require((a.category, a.disjoint) == (b.category, b.disjoint), "unmatched or split pair")
        for view, target in ((a, "Yes"), (b, "No")):
            truth, values = view.questions["binary"]
            require(truth == target and set(values) == set(arms), "binary scope mismatch")
            for item in values.values():
                s = item.reading.scores[1]
                require(np.isfinite(s) and item.reading.answers[2] == ("Yes" if s > threshold else "No"),
                        "changed binary score or threshold")
        result.append((a, b))
    return result


def summarize(values):
    out = {}
    for name, all_values in values.items():
        lo, hi = np.quantile(all_values[1:], (.025, .975))
        out.update({name: float(all_values[0]), name + "_lo": float(lo), name + "_hi": float(hi)})
    return out


def analyze(records, pair_ids, threshold, arms, contrasts, *, repeats, seed):
    panels = paired(records, pair_ids, arms, threshold)
    scores, changes = [], []
    for scope, batch in (("all", panels), ("disjoint", [p for p in panels if p[0].disjoint]),
                         ("tiny-matched", [p for p in panels if p[0].tiny])):
        require(batch, "empty matched scope")
        stable = [p for p in batch if not any(answer.unstable for r in p for answer in r.questions["binary"][1].values())]
        for phase, part in (("first", batch), ("stable", stable)):
            if phase == "stable" and (not stable or len(stable) == len(batch)):
                continue
            cats = [p[0].category for p in part]
            weights = np.vstack((np.ones((1, len(part))), cluster_counts(cats, repeats=repeats, seed=seed)))
            n = len(part)
            meta = dict(scope=scope, phase=phase, pairs=n, stable_pairs=len(stable), categories=len(set(cats)))
            per_arm = {}
            for arm in arms:
                matrix = [[r.questions["binary"][1][arm].reading for r in p] for p in part]
                raw = np.asarray([[r.scores[1] for r in row] for row in matrix])
                called = raw > threshold
                vals = ranking(raw, weights)
                vals.update(tpr=(weights @ called[:, 0])/n, fpr=(weights @ called[:, 1])/n)
                vals["accuracy_tau"] = (1 + vals["tpr"] - vals["fpr"])*.5
                for j, rule in enumerate(("strict", "tolerant")):
                    correct = [int(a.answers[j] == "Yes") + int(b.answers[j] == "No") for a, b in matrix]
                    vals["accuracy_" + rule] = weights @ correct / (2*n)
                per_arm[arm] = vals
                scores.append(meta | dict(head=arm[0], epoch=arm[1], k=576//arm[2],
                                          pair_ties=int((raw[:, 0] == raw[:, 1]).sum()),
                                          threshold_ties=int((raw == threshold).sum()),
                                          tp=int(called[:, 0].sum()), fp=int(called[:, 1].sum()))
                              | summarize(vals))
            for label, a, b in contrasts:
                delta = {"delta_"+k: per_arm[b][k]-v for k, v in per_arm[a].items()}
                changes.append(meta | dict(contrast=label, head=b[0], epoch=b[1], k=576//b[2],
                                           ref_head=a[0], ref_epoch=a[1], ref_k=576//a[2]) | summarize(delta))
    return dict(binary_metrics=scores, binary_changes=changes)
