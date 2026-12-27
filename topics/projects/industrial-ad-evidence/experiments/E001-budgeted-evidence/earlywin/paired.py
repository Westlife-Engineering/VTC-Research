"""K17. Timing and ROC deltas against controls measured on this same board."""

import numpy as np
from common import save
from earlywin.core import PRODUCTS6, population
from earlywin.latency import audit, sample
from earlywin.score import paired_roc
from scorecard import table, parents, read, roc_weights


def main():
    k14, k13, k16 = parents()[:3]
    manifest = [r for p in PRODUCTS6 for r in population(p)[1][16:]]
    times, peaks, board = audit(k14, manifest)
    summary = []
    detail = []
    sample(summary, detail, k14, "K14", manifest, {})
    table("latency.csv", summary)
    table("products.csv", detail)
    metrics = {a: [] for a in times}
    draws = []
    boots = []
    order = np.array([r["product"] for r in manifest])
    rng = np.random.default_rng(72361)
    for p in PRODUCTS6:
        rows = population(p)[1]
        gt = read(k13, p + "-predictions.json")
        fast = read(k16, p + "-predictions.json")
        assert gt["ids"] == fast["ids"] == [r["id"] for r in rows]
        z = {a: np.asarray((fast if "cache" in a else gt)["scores"][a]) for a in times}
        y = np.asarray([r["label"] for r in rows], bool)
        tiny = np.asarray([r["tiny"] for r in rows], bool)
        neg = ~y
        neg[:16] = False
        for a in times:
            metrics[a].append(roc_weights(z[a], neg)[tiny].mean())
        boots.append(paired_roc(z, neg, tiny, [3612, PRODUCTS6.index(p)], n=4000))
        ix = np.flatnonzero(order == p)
        draws.append(rng.choice(ix, size=(4000, len(ix))))
    draws = np.concatenate(draws, 1)
    results = []
    for arm, x in times.items():
        for ctrl, y in times.items():
            if arm == ctrl:
                continue
            delta = (x - y).mean(1)
            low, high = np.quantile(delta[draws].mean(1), [0.025, 0.975])
            score = np.array(metrics[arm]) - np.array(metrics[ctrl])
            lo, hi = np.quantile(np.mean([b[arm] - b[ctrl] for b in boots], 0), [0.025, 0.975])
            results.append(
                dict(
                    arm=arm,
                    base=ctrl,
                    ms=delta.mean(),
                    ms_low=low,
                    ms_high=high,
                    wins=int((delta < 0).sum()),
                    ms_forward=(x[:, 0] - y[:, 0]).mean(),
                    ms_reverse=(x[:, 1] - y[:, 1]).mean(),
                    delta_roc=score.mean(),
                    roc_low=lo,
                    roc_high=hi,
                    roc_wins=int((score > 0).sum()),
                )
            )
    table("deltas.csv", results)
    save(
        "summary.json",
        dict(board=board, stats=summary, macro={a: float(np.mean(m)) for a, m in metrics.items()}),
    )


if __name__ == "__main__":
    main()
