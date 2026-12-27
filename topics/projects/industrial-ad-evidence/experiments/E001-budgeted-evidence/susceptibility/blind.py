"""Y06. Object- and current-version rankings: deliberately separate from a site prior."""

import numpy as np
from common import save
from scorecard import table
from susceptibility.allocate import verify, half
from susceptibility.design import GROUPS
from susceptibility.outcomes import MODELS, CHANGES, NAMES
from susceptibility.learning import features, predict, margin


def objective(lo, hi, weights):
    d = hi - lo
    a = margin(lo)
    b = margin(hi)
    baseline = (a + b) / 2
    before = (a > 0).astype(float)
    after = (b > 0).astype(float)
    mixed = a + weights * (b - a)
    score = before + weights * (after - before)
    return dict(
        J=float(mixed.mean()),
        win=float(score.sum()),
        gain=float((mixed - baseline).mean()),
        gain_win=float((score - (before + after) / 2).sum()),
    )


def exact_object_null(lo, hi):
    # Conditional expected outcomes for all equal-size subsets plus exact spread.
    from itertools import combinations

    n = len(lo)
    delta = margin(hi) - margin(lo)
    win = (margin(hi) > 0).astype(float) - (margin(lo) > 0)
    picks = np.array(list(combinations(range(n), n // 2)))
    j = delta.mean(1)[picks].sum(1) / n - delta.mean() / 2
    w = win.sum(1)[picks].sum(1) - win.sum() / 2
    assert abs(j.mean()) < 1.0e-10 and abs(w.mean()) < 1.0e-10
    return j, w


def object_eval(d, w, raw, m, model, a, b, contrast):
    x = features(d, raw, m, a)
    normalized = {}
    rows = []
    for key in ("ref", "clean", "normal_risk"):
        v = x[key]
        agg = np.concatenate((v.mean(1), v.std(1)), axis=-1)[:, None, :]
        normalized[key] = predict(agg, w[".".join((model, contrast, "object", key))])[:, 0]
    i = NAMES.index("image")
    arr = d.arr[:, :, m, :, :3, i]
    for p in sorted(set(d.product)):
        for group in GROUPS:
            ix = np.flatnonzero(
                (d.product == p) & (d.group == group) & np.isin(d.split, ["same", "transfer"])
            )
            if not len(ix):
                continue
            lo, hi = arr[ix, :, a, :], arr[ix, :, b, :]
            delta = margin(hi) - margin(lo)
            # Compare unedited, known-site and post-edit controls, separately.
            scores = {k: v[ix] for k, v in normalized.items()}
            scores.update(first=lo[:, :, 0].mean(1), oracle=delta.mean(1))
            j, win = exact_object_null(lo, hi)
            for key, r in scores.items():
                t = half(r)
                result = objective(lo, hi, t[:, None])
                if key == "ref":
                    assert np.all(t == 0.5)
                rows.append(
                    dict(
                        product=p,
                        split=d.split[ix[0]],
                        group=group,
                        model=model,
                        contrast=contrast,
                        arm=key,
                        n=len(ix),
                        combinations=len(j),
                        null_J_sd=float(j.std()),
                        null_win_sd=float(win.std()),
                        p_upper=float((j >= result["gain"] - 1e-10).mean()),
                        **result
                    )
                )
    return rows


def dynamic(risk, lo, hi):
    """For each RGB variant rank all eight locations by *that variant's* response."""
    # [base,site,variant,location]; same frozen site selected using the edited observation only.
    assert risk.shape == (*lo.shape, 8)
    ix = np.arange(8)[None, :, None, None]
    assert np.isfinite(risk).all()
    # Tie-break deterministically with row-major ordering for binary actions.
    ranks = np.argsort(np.argsort(-risk, axis=-1, kind="stable"), axis=-1, kind="stable")
    choose = ranks < 4
    assert np.all(choose.sum(-1) == 4)
    outputs = {}
    for mode, alloc in (("current", choose), ("freeze", np.repeat(choose[:, :, 1:2], 3, 2))):
        scores, wins = [], []
        for shift in range(8):
            use = np.take_along_axis(alloc, (ix + shift) % 8, -1)[..., 0]
            J = margin(np.where(use, hi, lo))
            scores.append(J.mean())
            wins.append((J > 0).sum())
            if shift == 0:
                calls = use.sum((0, 1)).tolist()
        outputs[mode] = dict(
            J=float(scores[0]),
            win=int(wins[0]),
            gain=float(scores[0] - np.mean(scores)),
            gain_win=float(wins[0] - np.mean(wins)),
            base=calls[0],
            defect=calls[1],
            control=calls[2],
        )
    return outputs


def main():
    d, w, raw = verify()
    rows, controls = [], []
    for m, model in enumerate(MODELS):
        for a, b, name in CHANGES:
            rows.extend(object_eval(d, w, raw, m, model, a, b, name))
            for split in ("same", "transfer"):
                for group in GROUPS:
                    ix = np.flatnonzero((d.group == group) & (d.split == split))
                    if not len(ix):
                        continue
                    lo, hi = [d.arr[ix, :, m, j, :3, 0] for j in (a, b)]
                    data = dynamic(d.risks[ix, :, m, a], lo, hi)
                    for key, values in data.items():
                        controls.append(
                            dict(
                                split=split,
                                group=group,
                                model=model,
                                contrast=name,
                                arm=key,
                                n=len(ix),
                                sites=8 * len(ix),
                                **values
                            )
                        )
    table("object.csv", rows)
    table("current.csv", controls)
    save(
        "summary.json",
        dict(
            products=sorted(set(d.product)),
            objects=len(rows),
            current=len(controls),
            null="all within-product half-size object allocations or eight cyclic site shifts",
        ),
    )


if __name__ == "__main__":
    main()
