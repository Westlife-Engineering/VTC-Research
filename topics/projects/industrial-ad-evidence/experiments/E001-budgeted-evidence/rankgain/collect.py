"""RANK1. Existing scores only. Store first-view inputs apart from evaluation metadata."""

from math import comb
import numpy as np
from common import OUT, expired, save, parent_file, sha
from contrast.score import load, P, NAMES
from evidence.policy import standard
from peakspace.peaks import select
from phasegrid.score import split
from rankgain.exact import marginal
from scorecard import read, table, parents
from smalltower.score import TAPS, load as dino
from thresholdless.random_rank import shuffled

TASKS = {"qwen": 1.0, "dino": 1.5}
RATE = 1 / 3


def rank14(x, y, m=14):
    scores = x[y, None] > x[~y]
    return np.mean([comb(int(n), m) / comb((~y).sum(), m) for n in scores.sum(1)])


def sources(p, u22, d3, d9):
    q = read(u22)
    name, side, size, rows, h, g, z, _ = load(read(q["source"])["index"][p]["392"]["7B"])
    assert (name, side, size) == (p, 392, "7B")
    ids = [r["id"] for r in rows + h]
    u = read(u22, p + ".json")
    assert ids == u["ids"] == read(d9, p + ".json")["ids"]
    plans = u["plans"]["7B"]
    mat = [z[:, NAMES.index("b" + str(j))] for j in (12, 20)]
    pk = [select(m, 14, "pair") for m in mat]
    x, t = [standard(a.score) for a in pk]
    b = np.clip((x + t) / 2, x - 1, x + 1)
    np.testing.assert_array_equal(x, plans["only12"]["scores"])
    np.testing.assert_array_equal(b, plans["clip12_100"]["scores"])
    yield "qwen", rows, h, mat[0], np.stack([x, b], 1), [a.positions for a in pk]
    maps = []
    for s in (280, 784):
        run = read(d3)["index"][p][str(s)]
        assert ids == read(run, "design.json")["ids"]
        maps.append(dino(run, "half", s)[:, TAPS.index(12), 2])
    pk = [select(split(m, s), s // 14, method) for m, s, method in zip(maps, (280, 784), ("g2", "far32"))]
    x, t = [standard(a.score) for a in pk]
    b = np.clip((x + t) / 2, x - 1.5, x + 1.5)
    with np.load(parent_file(d9, p + ".npz")) as old:
        np.testing.assert_array_equal(b, old["g2_far32.score"])
    yield "dino", rows, h, maps[0].max(2), np.stack([x, b], 1), [a.positions for a in pk]


def features(grid, x):
    """Same first-layer features in both architectures. No query-pool statistics."""
    n = round(grid.shape[1] ** 0.5)
    data = grid.astype(float)
    rx = data.argsort(1)[:, ::-1]
    ordered = np.take_along_axis(data, rx, axis=1)
    np.testing.assert_array_equal(standard(ordered[:, :2].mean(1)), x)
    pos = rx[:, :2]
    yy = pos // n
    xx = pos % n
    gap = np.hypot(yy[:, 1] - yy[:, 0], xx[:, 1] - xx[:, 0]) / n
    radius = np.hypot((yy + 0.5) / n - 0.5, (xx + 0.5) / n - 0.5).mean(1)
    local = np.lib.stride_tricks.sliding_window_view(data.reshape(-1, n, n), (2, 2), axis=(1, 2))
    m = data.mean(1)
    sd = data.std(1)
    median = np.median(data, axis=1)
    peak = ordered[:, 0]
    stats = np.column_stack(
        [
            peak - ordered[:, 1],
            peak - median,
            peak - ordered[:, 2:8].mean(1),
            m,
            sd,
            local.mean((-2, -1)).max((1, 2)),
            gap,
            radius,
            ((data - m[:, None]) > 2 * sd[:, None]).mean(1),
        ]
    )
    v = x - x[:16].max()
    scalar = np.column_stack([x, abs(x), v, abs(v), v > 0, np.exp(-0.5 * v * v), x.clip(-6, 6) ** 2 / 6])
    return np.column_stack([scalar, standard(stats)]).clip(-6.0, 6.0)


def targets(s, y, key):
    x, b = s.T
    start = rank14(x, y)
    end = rank14(b, y)
    value, d, prob = marginal(s, y, RATE)
    q, d1, _ = marginal(s, y, RATE, m=1)
    # Integrate the polynomial derivative of degree <=14 exactly.
    nodes, w = np.polynomial.legendre.leggauss(8)
    credit = sum(weight * 0.5 * marginal(s, y, (node + 1) / 2)[1] for node, weight in zip(nodes, w))
    np.testing.assert_allclose(credit.sum(), end - start, atol=2e-13, rtol=0)
    delta = np.where(y, b - x, x - b)
    assert (d * delta >= -1e-13).all()
    favorable = delta > 0
    ideal = np.where(favorable, b, x)
    optimistic = rank14(ideal, y)
    pos = np.flatnonzero(y)
    neg = np.flatnonzero(~y)
    k = round(len(y) * RATE)
    forced = np.argsort(-d, kind="stable")[:k]
    assigned = x.copy()
    assigned[forced] = b[forced]
    # Every other item fixed at expectation. The top-K is diagnostic only.
    random = shuffled(s, len(s), neg, pos, k).sum(1).mean()
    z = dict(
        start=start,
        end=end,
        ceiling=optimistic,
        ideal_pos=rank14(np.where(y, ideal, x), y),
        ideal_neg=rank14(np.where(y, x, ideal), y),
        independent=value,
        shuffled=random,
        greedy=rank14(assigned, y),
        budget=k,
    )
    for name, ix in (("pos", pos), ("neg", neg)):
        weights = np.abs(d[ix])
        a = credit[ix]
        z.update(
            {
                name + "_" + k: v
                for k, v in dict(
                    n=len(ix),
                    useful=(d[ix] > 1e-12).sum(),
                    harmful=(d[ix] < -1e-12).sum(),
                    largest=weights.max() / max(weights.sum(), 1.0e-15),
                    mass=weights.sum(),
                    credit=a.sum(),
                    up=a.clip(0).sum(),
                    down=(-a).clip(0).sum(),
                ).items()
            }
        )
    return z, dict(gain=d * len(y), shapley=credit * len(y), pair=d1 * len(y))


def main():
    u22, d3, d9, proof = parents()[:4]
    assert read(proof)["maxerr"] < 1e-12
    summary = []
    for p in P:
        expired()
        for name, rows, h, grid, s, where in sources(p, u22, d3, d9):
            key = name + "." + p
            dev = rows[16:]
            y = np.array([bool(r["label"]) for r in dev])
            info, teachers = targets(s[16 : len(rows)], y, key)
            summary.append(dict(task=name, product=p, **info))
            X = features(grid, s[:, 0])
            ids = [r["id"] for r in rows + h]
            assert np.isfinite(X).all()
            save(key + ".json", dict(n=len(dev), ids=ids, head_columns=7))
            np.savez_compressed(
                OUT / (key + ".npz"),
                x=X,
                head=s[:, 0],
                score=s,
                locations=np.stack(where, 1),
                y=y,
                **teachers
            )
    table("product.csv", summary)
    save(
        "summary.json",
        dict(
            qwen=u22,
            dino=d3,
            d9=d9,
            proof=proof,
            rate=RATE,
            products=P,
            tasks=TASKS,
            position="Qwen merged 14x14 cells; DINO raw 20x20 then 56x56 patches. No masks used for targets.",
            target="All development anomalies, separately per product. Fit and visibility excluded.",
        ),
    )


if __name__ == "__main__":
    main()
