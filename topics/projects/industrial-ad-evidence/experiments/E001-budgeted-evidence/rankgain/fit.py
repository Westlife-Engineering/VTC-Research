"""RANK1. Freeze every prediction before scoring. Uses image labels in source products only."""

import numpy as np
from common import OUT, expired, parent_file, save, sha
from evidence.policy import ridge, RIDGE
from rankgain.collect import RATE, TASKS, P
from scorecard import read, parents


def input_only(job, task, p):
    key = task + "." + p
    cfg = read(job, key + ".json")
    with np.load(parent_file(job, key + ".npz")) as f:
        X = f["x"]
        head = f["head"]
    return cfg, X, head


def train_data(job, task, p):
    cfg, X, head = input_only(job, task, p)
    key = task + "." + p
    n = cfg["n"]
    dev = slice(16, 16 + n)
    with np.load(parent_file(job, key + ".npz")) as f:
        y = f["y"].astype(float)
        G = f["gain"]
        P1 = f["pair"]
        A = f["shapley"]
        x, b = f["score"].T
    np.testing.assert_array_equal(x, head)
    # Legacy H02 soft-change label at each arm's normal-fit threshold.
    sig = lambda z: 1 / (1 + np.exp(-np.clip(2 * (z[dev] - z[:16].max()), -30, 30)))
    soft = (y - 2 * (1 - y)) * (sig(b) - sig(x))
    heavy = np.argmax(np.abs(G) * (1 - y))
    trim = G.copy()
    if y[heavy] == 0:
        trim[heavy] = 0.0
    rng = np.random.default_rng(int(sha(("RANK1/" + p).encode())[:12], 16))
    target = dict(
        gain=G,
        positive=G * y,
        negative=G * (1 - y),
        pair=P1,
        attribution=A,
        trim=trim,
        utility=soft,
        shift=b[dev] - x[dev],
        risk=y,
        shuffle=rng.permutation(G),
    )
    return X[dev], x[dev], x[:16].max(), target


def heuristics(head, bound):
    return dict(boundary=-abs(head - bound), high=head, unit=-abs(head - 1))


def choose(v, k):
    ix = np.argsort(-v, kind="stable")[:k]
    out = np.zeros(len(v), bool)
    out[ix] = True
    return out


def estimate(job, task, test, train):
    # No overlap of examples in training and deployment for registered fits.
    data = [train_data(job, task, p) for p in train]
    cfg, X, head = input_only(job, task, test)
    tx = np.concatenate([d[0] for d in data])
    weight = np.concatenate([np.full(len(d[0]), 1 / len(d[0])) for d in data])
    names = list(data[0][3])
    Y = np.concatenate([np.column_stack([d[3][k] for k in names]) for d in data])

    def solve(n, suffix):
        center, scale, out, beta = ridge(tx[:, :n], Y, weight)
        predict = lambda a: ((a[:, :n] - center) / scale) @ beta + out
        model = dict(
            center=center.tolist(), scale=scale.tolist(), out=out.tolist(), beta=beta.tolist(), targets=names
        )
        keys = lambda a: {name + suffix: v for name, v in zip(names, predict(a).T, strict=True)}
        return keys(tx), keys(X), model

    source, pred, beta = solve(X.shape[1], "")
    a, b, scalar = solve(cfg["head_columns"], "_scalar")
    for k in ("gain_scalar", "risk_scalar", "utility_scalar"):
        source[k] = a[k]
        pred[k] = b[k]
    pred.update(heuristics(head, head[:16].max()))
    for k in heuristics(head, head[:16].max()):
        source[k] = np.concatenate([heuristics(x, t)[k] for _, x, t, _ in data])
    export = {}
    cuts = {}
    for k, v in pred.items():
        # Empirical tertile, equal product weights, no target pool quantile.
        order = np.argsort(source[k], kind="stable")
        index = np.searchsorted(np.cumsum(weight[order]) / weight.sum(), 1.0 - RATE)
        cuts[k] = float(source[k][order[index]])
        batch = np.zeros(len(v), bool)
        for ix in [slice(16), slice(16, 16 + cfg["n"]), slice(16 + cfg["n"], None)]:
            batch[ix] = choose(v[ix], round(len(v[ix]) * RATE))
        export[k + ".batch"] = batch
        export[k + ".online"] = v > cuts[k]
        export[k + ".pred"] = v
    return export, dict(
        train=train, n=len(tx), ridge=RIDGE, all=beta, scalar=scalar, cuts=cuts, arms=list(pred)
    )


def main():
    source = parents()[0]
    assert set(read(source)["products"]) == set(P)
    for task in TASKS:
        for p in P:
            expired()
            train = [q for q in P if q != p]
            assert len(train) == 5
            out, model = estimate(source, task, p, train)
            key = task + "." + p
            save(key + ".json", model)
            np.savez_compressed(OUT / (key + ".npz"), **out)
    save(
        "summary.json",
        dict(
            source=source,
            products=P,
            tasks=TASKS,
            rate=RATE,
            arms=model["arms"],
            target="Gradient of exact all-anomaly vs 14 control ranking probability; image labels from five source products.",
            fit="Closed-form equal product ridge with intercept. No optimizer, random shuffle derived per product, no tuning.",
            batch="Separate within each role, rounded one third.",
            online="Weighted training priority 2/3 quantile.",
        ),
    )


if __name__ == "__main__":
    main()
