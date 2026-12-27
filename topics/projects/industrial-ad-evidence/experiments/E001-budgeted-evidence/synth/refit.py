"""D20. Delete one normal per product, recompute both scales and the trigger."""

import json
import numpy as np

from common import EXPAND, OUT, PRODUCTS, parent_file, save
from evidence.verify import groups
from scorecard import table, roc_weights


def schedules(first, second, ix):
    def refit(x):
        return (x - x[ix].mean()) / x[ix].std()

    lo, hi = refit(first), refit(second)
    fused = (lo + hi) / 2
    low = np.zeros_like(lo, dtype=bool)
    high = lo > 1
    near = np.abs(lo - lo[ix].max()) <= 1
    active = {"first": low, "fixed": low, "always": ~low, "high": high, "near": near}
    scores = dict(
        first=lo, fixed=hi, always=fused, high=np.where(high, fused, lo), near=np.where(near, fused, lo)
    )
    return {k: (scores[k], active[k], scores[k] > scores[k][ix].max()) for k in scores}


def product(p, run):
    rows, h, g, _ = groups(p)
    n = len(rows)
    raw = json.loads(parent_file(run, p + ".json").read_text())
    assert raw["ids"] == [r["id"] for r in rows + h]
    pos, neg = g["pos"], g["neg"]
    tiny = pos[g["tiny"][pos]]
    dev = np.arange(16, n)
    stop = np.array(raw["scores"]["stop"])
    full = np.array(raw["scores"]["b20.6.alone"])
    # Standardizing the existing z-scores again is invariant to a positive
    # affine transform; the original sixteen-case branch must agree exactly on alerts.
    base = schedules(stop, full, np.arange(16))
    for key, reference in [
        ("first", "stop"),
        ("high", "b20.6.high"),
        ("always", "b20.6.always"),
        ("fixed", "b20.6.alone"),
    ]:
        v = np.array(raw["scores"][reference])
        assert np.array_equal(base[key][2], v > v[:16].max())
    data = []
    for i in range(-1, 16):
        keep = np.arange(16)
        if i >= 0:
            keep = keep[keep != i]
        arms = schedules(stop, full, keep)
        for name, (score, active, alert) in arms.items():
            v0, orig, before = base[name]
            data.append(
                dict(
                    product=p,
                    arm=name,
                    omit=i,
                    omitted="" if i == -1 else rows[i]["id"],
                    calls=int(active[dev].sum()),
                    normal_calls=int(active[neg].sum()),
                    micro=int(alert[tiny].sum()),
                    fp=int(alert[neg].sum()),
                    tp=int(alert[pos].sum()),
                    gate_changed=int((active[dev] != orig[dev]).sum()),
                    decision_changed=int((alert[dev] != before[dev]).sum()),
                    win=int((score[g["ix"]] > score[n:]).sum()),
                    roc05=float(roc_weights(score, neg)[tiny].mean()),
                    different_alerts_vs_high=int((alert[dev] != arms["high"][2][dev]).sum()),
                )
            )
    return data


def exact(draws):
    # One independent uniform deletion per product. This is a sensitivity
    # distribution, not a confidence interval or a production estimate.
    a = np.asarray(draws)
    dist = np.ones(1, dtype=np.int64)
    start = 0
    for row in a:
        lo = row.min()
        start += int(lo)
        dist = np.convolve(dist, np.bincount(row - lo))
    assert dist.sum() == a.shape[1] ** len(a)
    cdf = dist.cumsum() / dist.sum()
    q = np.searchsorted(cdf, [0.025, 0.5, 0.975]) + start
    return dict(
        mean=float(a.mean(1).sum()),
        minimum=start,
        maximum=start + len(dist) - 1,
        q=q.tolist(),
        frequency=dist.tolist(),
    )


def main():
    (run,) = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    products = PRODUCTS + EXPAND
    rows = [r for p in products for r in product(p, run)]
    table("products.csv", rows)
    result = {}
    for name in ("first", "fixed", "always", "high", "near", "near-high"):
        obj = result[name] = {}
        for field in (
            "micro",
            "fp",
            "tp",
            "calls",
            "normal_calls",
            "gate_changed",
            "decision_changed",
            "win",
            "different_alerts_vs_high",
            "roc05",
        ):

            def values(key):
                return np.array(
                    [[r[field] for r in rows if r["arm"] == key and r["product"] == p] for p in products]
                )

            a = values(name) if name != "near-high" else values("near") - values("high")
            assert a.shape == (6, 17)
            if field == "roc05":
                v = obj[field] = dict(
                    base=float(a[:, 0].mean()),
                    mean=float(a[:, 1:].mean()),
                    minimum=float(a[:, 1:].min(1).mean()),
                    maximum=float(a[:, 1:].max(1).mean()),
                )
            else:
                v = obj[field] = dict(base=int(a[:, 0].sum()), **exact(a[:, 1:]))
            print(name, field, *[round(v[k], 4) for k in ("base", "mean", "minimum", "maximum")], v.get("q"))
    save("summary.json", result)


if __name__ == "__main__":
    main()
