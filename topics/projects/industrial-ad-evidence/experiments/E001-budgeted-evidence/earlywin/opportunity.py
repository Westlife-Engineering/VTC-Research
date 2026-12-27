"""K25. Exact conditional area null with independent per-query window draws."""

import itertools
from functools import lru_cache
from math import comb
import numpy as np
from common import expired, save
from earlywin.core import CONFIGS, SIZES, grid_labels
from earlywin.width import PLANS, FILL, load
from earlywin.wider import PAIRS
from earlywin.score import readpos, top2
from evidence.verify import mask_cells
from scorecard import read, parents, table
from vision.analyze import reduce
from scale.score import alerts

DEPTHS = (8, 12, 14, 16, 18, 20, 23)


@lru_cache(None)
def combinations(lo, hi):
    low = CONFIGS[PLANS[lo]]
    high = CONFIGS[PLANS[hi] if hi < 784 else "all"]
    lists = [list(itertools.combinations(range(n), k)) for n, k in zip(high, low)]
    assert low[-1] == 0
    ids = [xs + tuple(v + high[0] for v in ys) for xs, ys, _ in itertools.product(*lists)]
    return np.asarray(ids), high[:2]


def candidates(x, lo, hi):
    # Per window only the two largest cells can be among the two largest overall.
    # Original raster tie breaking is preserved via their ascending ordinal rank.
    labels = grid_labels()
    rank = np.argsort(np.argsort(-x, axis=1, kind="stable"), axis=1)
    groups = []
    for length, count in zip((64, 32), combinations(lo, hi)[1]):
        windows = np.flatnonzero(np.array(SIZES) == length)
        values = np.stack([np.sort(rank[:, labels == w], axis=1)[:, :2] for w in windows], 1)
        available = np.stack([(x[:, labels == w] != FILL).all(1) for w in windows], 1)
        assert np.all(available.sum(1) == count)
        groups.append(values[available].reshape(len(x), count, 2))
    arr = np.concatenate(groups, 1)
    sets = combinations(lo, hi)[0]
    chosen = arr[:, sets].reshape(len(x), len(sets), -1)
    # rank is unique, so ties follow stable raster order.
    ranks = np.sort(np.partition(chosen, 1, axis=2)[:, :, :2], axis=2)
    ix = np.argsort(rank, axis=1)[np.arange(len(x))[:, None, None], ranks]
    scores = x[np.arange(len(x))[:, None, None], ix].astype(float).mean(2)
    assert (scores > -1).all()
    return scores, ix


def opportunity(pos, neg, m=14):
    """Per positive and per choice, integrate m distinct controls and their independent choices."""
    assert neg.shape[0] >= m and m >= 1
    u, idx = np.unique(pos, return_inverse=True)
    coeff = np.zeros((len(u), m + 1))
    coeff[:, 0] = 1
    for control in neg:
        # Strict exceedance, ties get zero.
        probability = np.searchsorted(np.sort(control), u, side="left") / len(control)
        coeff[:, 1:] += probability[:, None] * coeff[:, :-1]
    scores = coeff[:, m] / comb(len(neg), m)
    return scores[idx.reshape(pos.shape)]


def compare_controls(z, ix, g, n, mask):
    tiny = g["pos"][g["tiny"][g["pos"]]]
    hit = mask[np.arange(len(tiny))[:, None, None], ix[tiny]].any(2)
    wins = []
    for i, h in zip(g["ix"], z[n:], strict=True):
        wins.append((np.searchsorted(np.sort(h), z[i], side="left") / len(h)).mean())
    return hit, float(sum(wins))


def diagnostic(x, sel, g, n, mask, lo, hi):
    thin = np.where(sel, x, FILL)
    assert (thin != FILL).sum(1).min() == lo // 4
    tiny = g["pos"][g["tiny"][g["pos"]]]
    neg = g["neg"]
    controls = {
        "narrow": (reduce(thin, 2)[:, None], top2(thin)[:, None]),
        "all": (reduce(x, 2)[:, None], top2(x)[:, None]),
        "random": candidates(x, lo, hi),
    }
    rec = {"subsets": controls["random"][0].shape[1]}
    for label, (z, ix) in controls.items():
        hit, wins = compare_controls(z, ix, g, n, mask)
        w = opportunity(z[tiny], z[neg])
        if label != "random":
            np.testing.assert_allclose(w[:, 0], alerts(z[tiny] > z[neg, 0], 14))
        rec[label + "_m14"] = float(w.mean())
        rec[label + "_joint"] = float((w * hit).mean())
        rec[label + "_hit"] = float(hit.mean(1).sum())
        rec[label + "_win"] = wins
    for a, b in (("narrow", "random"), ("random", "narrow"), ("all", "random"), ("random", "all")):
        rec[a + "_" + b] = float(opportunity(controls[a][0][tiny], controls[b][0][neg]).mean())
    for target in ("narrow", "all"):
        pos = 0.5 * (
            rec[target + "_random"] - rec["random_m14"] + rec[target + "_m14"] - rec["random_" + target]
        )
        normal = 0.5 * (
            rec["random_" + target] - rec["random_m14"] + rec[target + "_m14"] - rec[target + "_random"]
        )
        rec[target + "_pos"] = pos
        rec[target + "_normal"] = normal
        assert abs(pos + normal - rec[target + "_m14"] + rec["random_m14"]) < 1.0e-9
    return rec


def main():
    root = parents()[0]
    parts = []
    groups = {}
    for p, job in read(root)["index"].items():
        name, rows, h, g, ref, maps = load(job)
        assert p == name
        tiny = g["pos"][g["tiny"][g["pos"]]]
        mask = mask_cells([rows[i] for i in tiny], 14) > 0
        for arm in ("mean", "fixed"):
            for lo, hi in PAIRS:
                for depth in DEPTHS:
                    expired()
                    x = maps[arm + str(hi) if hi != 784 else "full", depth]
                    sel = maps[arm + str(lo), depth] != FILL
                    result = diagnostic(x, sel, g, len(rows), mask, lo, hi)
                    parts.append(dict(product=p, policy=arm, lo=lo, hi=hi, depth=depth, **result))
                    groups.setdefault((arm, lo, hi, depth), []).append(result)
        print(p, flush=True)
    combined = []
    for (arm, lo, hi, k), group in groups.items():
        assert len(group) == 6
        rec = dict(policy=arm, lo=lo, hi=hi, depth=k)
        for name in group[0]:
            agg = np.sum if name.endswith(("_hit", "_win")) else np.mean
            rec[name] = float(agg([r[name] for r in group]))
        combined.append(rec)
    table("products.csv", parts)
    table("summary.csv", combined)
    save(
        "summary.json",
        dict(arms=len(combined), subsets={f"{lo}-{hi}": len(combinations(lo, hi)[0]) for lo, hi in PAIRS}),
    )


if __name__ == "__main__":
    main()
