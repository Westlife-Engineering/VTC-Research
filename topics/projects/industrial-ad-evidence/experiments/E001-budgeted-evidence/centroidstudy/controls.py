"""Precompute null and refit heads before evaluating held-out development masks."""

import numpy as np
from common import OUT, save, parent_file, expired
from scorecard import read, parents, table
from centroidstudy.base import reload_data, train, matrix, convert, P

N = 24
SEED = 48862
CHECK = ("VH", "HR", "VHR")


def nulls(q, z, sub):
    # Assign only to other retained targets in the same product, shape and peak rank.
    y = z["tag"][sub]
    rank = z["rank"][sub]
    shape = z["shape"][sub]
    arms = []
    for it in range(N):
        rng = np.random.default_rng([SEED, P.index(q), it])
        shuffled = np.empty_like(y)
        target = np.full(len(y), -1)
        for r in (0, 1):
            for s in np.unique(shape):
                idx = np.flatnonzero((rank == r) & (shape == s))
                assert len(idx) >= 2
                order = rng.permutation(idx)
                target[order] = np.roll(order, 1)
        assert np.all(target != np.arange(len(y))) and np.array_equal(np.sort(target), np.arange(len(y)))
        shuffled[:] = y[target]
        turns = rng.integers(0, 4, size=len(y))
        a, b = y.T
        t = np.stack([y, np.stack([-b, a], -1), -y, np.stack([b, -a], -1)])
        rotated = t[turns, np.arange(len(y))]
        np.testing.assert_array_equal((rotated**2).sum(-1), (y**2).sum(-1))
        arms.extend((shuffled, rotated))
    return np.hstack(arms)


def main():
    fit = parents()[0]
    d = reload_data(fit)
    counts = []
    for p in P:
        expired()
        record = {}
        models = {}

        def run(key, name, drop=None, fold=None, targets=None):
            b, c, n = train(d, p, key, fold, drop, targets)
            models[name + ".weight"] = b
            models[name + ".bias"] = c
            v = matrix(d[p]["test"], key) @ b + c
            counts.append(dict(product=p, arm=name, n=n, source_excluded=drop, eval_parity=fold))
            return v

        def add(name, v):
            record[name + ".value"] = v
            record[name + ".ix"] = convert(d[p]["sites"], v)

        for key in CHECK:
            for fold in (0, 1):
                name = key + f".parity{fold}"
                add(name, run(key, name, fold=fold))
            for q in P:
                if q != p:
                    name = key + ".drop." + q
                    add(name, run(key, name, drop=q))
        null = run("VHR", "nulls", targets=nulls)
        for k in range(N):
            for j, tag in enumerate(("shuffle", "turn")):
                name = tag + f".{k:02d}"
                add(name, null[:, 4 * k + 2 * j : 4 * k + 2 * j + 2])
        np.savez_compressed(OUT / (p + ".pred.npz"), **record)
        np.savez_compressed(OUT / (p + ".model.npz"), **models)
        print(p, len(record), flush=True)
    table("design.csv", counts)
    save("summary.json", dict(fit=fit, n=N, seed=SEED, arms=CHECK))


if __name__ == "__main__":
    main()
