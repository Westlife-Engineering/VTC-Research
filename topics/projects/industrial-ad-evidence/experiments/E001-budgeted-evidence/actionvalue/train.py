"""Fixed ridge on paired localization utility. Synthetic teachers use disjoint template groups."""
import numpy as np
from common import OUT, expired, save
from scorecard import read, parents, table
from contrast.score import P
from centroidstudy.base import matrix
from subpatch.features import ridge
from reviewpath.cpu import Review
from actionvalue.signals import corpus, labels

NAMES = ("net", "failure", "success", "rescue", "damage", "mismatch", "shuffle",
         "continuous", "shortfall", "quality", "net12", "arbitrary")


def teacher(z, d, ix):
    u, v, alt = z.T
    before, after, last = (z >= .5).astype(int).T
    key = d["z"]["shape"][::2][ix]
    other = np.arange(len(ix))
    for row in np.unique(key):
        j = np.flatnonzero(key == row)
        other[j] = np.roll(j, 1)
    assert np.array_equal(np.sort(other), np.arange(len(ix)))
    net = after - before
    values = np.column_stack([net, 1 - before, after, net > 0, net < 0,
                              after[other] - before, net[other], v - u, 1 - u, v, last - before,
                              v[other] - u])
    return values, int((other == np.arange(len(ix))).sum())


def run(data, p, j, engine, params):
    # Every validation template is of the opposite parity, across all products.
    others = [q for q in P if q != p]
    source = []
    target = []
    for q in others:
        d = data[q]
        sub = d["z"]["near"] & (d["z"]["base"] % 4 == j)
        source.append(matrix(d["x"], "VH")[sub])
        target.append(d["z"]["tag"][sub])
    w, b = ridge(np.vstack(source), np.vstack(target))
    tag = f"j{j}."
    params[tag + "vh"] = w
    params[tag + "offset"] = b
    training = []
    trace = []
    for q in others + [p]:
        expired()
        d = data[q]
        base = d["synthetic"]["idx"] // 60
        test = p == q
        sub = (base % 2 != j % 2) if test else (base % 4 == (j ^ 2))
        if not sub.any():
            assert not test
            continue
        ix, signals, y = labels(d, w, b, sub, engine)
        output, count = teacher(y, d, ix)
        trace.append(dict(held=p, round=j, product=q, test=test, n=len(ix), self_pairs=count,
                          vh=len(np.vstack(source)), gain=(output[:, 0] > 0).sum(),
                          loss=(output[:, 0] < 0).sum(), seeds=".".join(map(str, np.unique(ix // 60)))))
        if test:
            valid = (ix, signals, y)
        else:
            training.append((signals, output))
    x, targets = [np.vstack(v) for v in zip(*training, strict=True)]
    ix, test, y = valid
    actual = data[p]["real"]
    names = []
    pred = []
    held = []
    for key, width in (("local", x.shape[1]), ("coarse", 7)):
        model, intercept = ridge(x[:, :width], targets)
        params[tag + key + "_w"] = model
        params[tag + key + "_b"] = intercept
        for features, result in ((test, held), (actual["v"], pred)):
            score = features[:, :width] @ model + intercept
            for i, ref in ((0, score[:, 1] + score[:, 2] - 1), (0, score[:, 3] - score[:, 4]),
                           (7, score[:, 8] + score[:, 9] - 1)):
                np.testing.assert_allclose(score[:, i], ref, atol=1.e-10, rtol=0)
            result.append(score)
        names.extend([key + "_" + k for k in NAMES])
    return names, np.column_stack(pred), (ix, np.column_stack(held), y), trace


def main():
    jobs = parents()[:6]
    plan = parents()[6]
    data = {read(job)["product"]: corpus(job, plan) for job in jobs}
    assert set(data) == set(P) and len({d["templates"] for d in data.values()}) == 1
    ids = {i for d in data.values() for i in d["cfg"]["bases"]}
    assert len(ids) == 96 and not any(ids.intersection(d["cfg"]["ids"]) for d in data.values())
    engine = Review()
    folds = []
    for p in P:
        print(p, len(data[p]["synthetic"]["idx"]), "synthetic early", flush=True)
        params = {}
        values = []
        tests = []
        for j in range(4):
            names, pred, test, trace = run(data, p, j, engine, params)
            values.append(pred)
            tests.append(test)
            folds.extend(trace)
        idx = data[p]["synthetic"]["idx"]
        actual = data[p]["real"]
        hold = np.zeros((len(idx), len(names)))
        truth = np.zeros((len(idx), 3))
        count = np.zeros(len(idx), int)
        for ix, z, y in tests:
            pos = idx.searchsorted(ix)
            hold[pos] += z / 2
            truth[pos] += y / 2
            count[pos] += 1
        assert np.all(count == 2)
        np.savez_compressed(OUT / (p + ".weights.npz"), **params)
        np.savez_compressed(OUT / (p + ".pred.npz"), real=np.stack(values), ids=actual["id"],
                            low=actual["v"], names=names, idx=idx, held=hold, truth=truth,
                            held_predict=np.vstack([t[1] for t in tests]), held_id=np.concatenate([t[0] for t in tests]),
                            held_truth=np.vstack([t[2] for t in tests]))
    table("audit.csv", folds)
    save("summary.json", dict(inputs=parents(), models=names, primary="local_net", penalty=.1, templates=960,
         n=sum(len(v["synthetic"]["idx"]) for v in data.values()), engine=engine.meta, folds=4,
         checks="Frozen real centers. One product out. disjoint VH/action/test template groups."))


if __name__ == "__main__":
    main()
