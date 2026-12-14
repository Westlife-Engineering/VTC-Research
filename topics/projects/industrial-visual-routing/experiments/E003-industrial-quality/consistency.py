"""Matched rank uncertainty and failure overlap. No configuration or threshold is tuned."""

from __future__ import annotations
import math
from analysis_core import *
from shared.specs import MAIN, M3

CORE = MAIN[2:]
FAMILIES = (("C", "B"), ("C", "L"), ("Q", "N"), ("UD", "UP"), ("LD", "LP"))
DEF_GROUPS = (
    "positive",
    "micro",
    "larger",
    "low_contrast",
    "micro_low",
    "normal",
    "high_texture",
    "middle_texture",
    "low_texture",
    "highlight",
)
TXT_GROUPS = ("verified", "analog", "digital", "point", "leading", "short", "cross_block")


def uncertainty(base, est, out):
    """Use the exact common resampling stream and count ties fractionally."""
    metric = base["metric"]
    core = list(CORE)
    enc = [a for a in M3 if a in est]
    roster = dict(M1_192=core, approximate=core + enc + ["Z"])
    candidates = sorted(l for l in est if spec(l).k == 192)
    if set(candidates) != set(core):
        roster["all_192"] = candidates
    for title, arms in roster.items():
        mat = np.array([est[a][metric] for a in arms])
        observed = mat[:, 0].copy()
        ok = np.isfinite(mat).all(0)
        assert ok[0] and np.sum(ok) > 1
        mat = mat[:, ok][:, 1:]
        # A tied maximum contributes a fraction to every tied method.
        high = mat.max(0)
        ties = abs(mat - high[None, :]) < 1e-12
        credit = ties / ties.sum(0)[None, :]
        assert math.isclose(credit.mean(1).sum(), 1, abs_tol=1e-12)
        for i, label in enumerate(arms):
            rank = 1 + ((mat - mat[i][None, :]) > 1e-12).sum(0)
            out["ranks"].append(
                dict(
                    **base,
                    menu=title,
                    arm=label,
                    arms=len(arms),
                    value=observed[i],
                    point_rank=1 + int((observed > observed[i] + 1e-12).sum()),
                    top_share=np.mean(credit[i]),
                    outright=int((credit[i] == 1).sum()),
                    tied_top=int(((credit[i] > 0) & (credit[i] < 1)).sum()),
                    valid_reps=len(rank),
                    median_rank=np.median(rank),
                    rank_p05=np.quantile(rank, 0.05, method="inverted_cdf"),
                    rank_p95=np.quantile(rank, 0.95, method="inverted_cdf"),
                )
            )
    # Secondary single-step simultaneous band per (scale, library). Excludes the
    # descriptive interactions, other libraries, ranks and slicing analyses.
    pairs = [p for p in FAMILIES if p[0] in est and p[1] in est]
    diff = np.asarray([est[a][metric] - est[b][metric] for a, b in pairs])
    keep = np.isfinite(diff[:, 1:]).all(0)
    deviations = diff[:, 1:][:, keep] - diff[:, 0:1]
    sd = deviations.std(1, ddof=1)
    take = sd > 1e-12
    critical = None
    if take.any():
        m = np.abs(deviations[take] / sd[take, None]).max(0)
        critical = float(np.quantile(m, 0.95, method="higher"))
    for i, (a, b) in enumerate(pairs):
        point = diff[i, 0]
        pad = sd[i] * critical if take[i] else None
        out["within_family"].append(
            dict(
                **base,
                arm=a,
                reference=b,
                comparisons=len(pairs),
                nonconstant=int(take.sum()),
                joint_reps=int(keep.sum()),
                standard_error=sd[i],
                critical=critical,
                **ci(diff[i]),
                simultaneous_low=None if pad is None else point - pad,
                simultaneous_high=None if pad is None else point + pad,
            )
        )


def summarize(d, scale, samples, arms, est, masks, out):
    readout = d == "TRODO"
    measured = masks["verified"] if readout else np.ones(len(samples), bool)
    meta = dict(source=d, scale=scale)
    uncertainty(dict(**meta, metric="exact" if readout else "auroc", n=int(measured.sum())), est, out)
    names = TXT_GROUPS if readout else DEF_GROUPS
    correct = {a: column(rows, "ok").astype(bool) for a, rows in arms.items()}
    dense = correct["D"]
    for name in names:
        m = masks[name]
        if not m.any():
            continue
        assert np.all(measured[m])
        ref = dense[m]
        panel = np.stack([correct[a][m] for a in CORE])
        count = panel.sum(axis=0)
        assert panel.shape == (8, m.sum())
        for j in range(9):
            subset = count == j
            out["common_errors"].append(
                dict(
                    **meta,
                    slice=name,
                    n=int(m.sum()),
                    arms=" ".join(CORE),
                    correct_arms=j,
                    dense_correct=int((ref & subset).sum()),
                    dense_wrong=int((~ref & subset).sum()),
                    all_images=int(subset.sum()),
                )
            )
        if readout:
            continue
        positive = name in ("positive", "micro", "larger", "low_contrast", "micro_low")
        assert all(bool(s["gold"]) == positive for i, s in enumerate(samples) if m[i])
        # Report even single-item strata; do not rank such strata by accuracy.
        by = defaultdict(list)
        for i in np.where(m)[0]:
            by[samples[i]["category"]].append(i)
        for cls, idx in sorted(by.items()):
            for label in MAIN:
                rows = [arms[label][i] for i in idx]
                counts = transfer(dense[idx], correct[label][idx])
                h = dict(
                    **meta,
                    category=cls,
                    slice=name,
                    arm=label,
                    positive=int(positive),
                    **counts,
                    groups=len({samples[i]["group_id"] for i in idx}),
                    alarms=int(column(rows, "alarm").sum()),
                    fixed_D=int(column(rows, "at_dense").sum()),
                    mean_score=column(rows, "s").mean(),
                )
                if spec(label).n == 576:
                    h.update(
                        hot_share=column(rows, "hot_share").mean(),
                        hot_area=column(rows, "hot_area").mean(),
                    )
                    if positive:
                        h.update(
                            coverage=column(rows, "coverage").mean(),
                            missed=int((column(rows, "hit") == 0).sum()),
                        )
                out["category_slices"].append(h)
