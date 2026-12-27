"""RANK1. Refit across shared source permutations and source-control deletions."""

from math import comb
from types import SimpleNamespace
import numpy as np
from common import OUT, expired, parent_file, save, sha
from evidence.policy import ridge
from evidence.verify import groups
from rankgain.collect import TASKS, P, RATE
from rankgain.exact import marginal
from rankgain.score import bands
from scorecard import parents, read, table

REPEATS = 4096


def load(source, task, p):
    rows, h, g, _ = groups(p)
    job = read(source)["source"]
    key = task + "." + p
    assert [r["id"] for r in rows + h] == read(job, key + ".json")["ids"]
    dev = slice(16, len(rows))
    with np.load(parent_file(job, key + ".npz")) as f:
        x = f["x"][dev]
        s = f["score"][dev]
        y = f["y"]
        d = f["gain"]
    with np.load(parent_file(source, key + ".npz")) as f:
        assigned = f["gain.batch.call"][dev]
    return SimpleNamespace(
        s=s,
        y=y,
        x=x,
        d=d,
        action=assigned,
        name=p,
        ids=[r["id"] for r in rows[dev]],
        tiny=np.array(g["tiny"])[dev][y],
    )


def train(parts, targets, X):
    x = np.concatenate([p.x for p in parts])
    w = np.concatenate([np.full(len(p.x), 1 / len(p.x)) for p in parts])
    y = np.concatenate([targets[p.name] for p in parts])
    mu, sd, b, beta = ridge(x, y, w)
    return (((X - mu) / sd) @ beta + b).T


def score(p, priority):
    ix = np.argsort(-priority, axis=1, kind="stable")[:, : p.action.sum()]
    call = np.zeros_like(priority, dtype=bool)
    np.put_along_axis(call, ix, True, 1)
    assert (call.sum(1) == p.action.sum()).all()
    s = np.where(call, p.s[:, 1], p.s[:, 0])
    count = np.sum(s[:, p.y, None] > s[:, None, ~p.y], 2)
    n = int((~p.y).sum())
    lookup = np.array([comb(k, 14) / comb(n, 14) for k in range(n + 1)])
    m = lookup[count]
    return np.column_stack([m.mean(1), m[:, p.tiny].mean(1)]), call


def shuffle(p, mode):
    group = bands(p.s[:, 0])
    if mode == "all":
        group[:] = 0
    elif mode == "label":
        group = group * 2 + p.y
    rng = np.random.default_rng(int(sha(("RANK1d/" + mode + "/" + p.name).encode())[:12], 16))
    y = np.tile(p.d[:, None], (1, REPEATS))
    for k in np.unique(group):
        use = np.flatnonzero(group == k)
        order = rng.random((len(use), REPEATS)).argsort(axis=0)
        y[use] = p.d[use][order]
    return y


def main():
    source = parents()[0]
    comparisons = []
    jackknife = []
    cache = {}
    for task in TASKS:
        ds = {p: load(source, task, p) for p in P}
        full = {p: v.d[:, None] for p, v in ds.items()}

        def fold(name):
            return [ds[k] for k in P if k != name]

        def evaluate(ys):
            stack = []
            for p, item in ds.items():
                expired()
                r = train(fold(p), ys, item.x)
                s, m = score(item, r)
                if r.shape[0] == 1:
                    np.testing.assert_array_equal(m[0], item.action)
                stack.append(s)
            return np.stack(stack)

        original = evaluate(full)[:, 0, :]
        cache[task + ".base"] = original
        ref = original.mean(0)
        for mode in ("all", "band", "label"):
            ys = {p: shuffle(v, mode) for p, v in ds.items()}
            draws = evaluate(ys)
            cache[task + "." + mode] = draws
            for i, field in enumerate(("all14", "m14")):
                sample = draws[:, :, i].mean(0)
                comparisons.append(
                    dict(
                        task=task,
                        arm=mode,
                        field=field,
                        observed=ref[i],
                        mean=sample.mean(),
                        lower=np.quantile(sample, 0.025),
                        upper=np.quantile(sample, 0.975),
                        ge=(np.count_nonzero(sample >= ref[i] - 1.0e-12) + 1) / (1 + len(sample)),
                    )
                )
        for p, item in ds.items():
            for ix in np.flatnonzero(~item.y):
                expired()
                use = np.arange(len(item.y)) != ix
                a = item.s[use]
                y = item.y[use]
                _, grad, _ = marginal(a, y, RATE)
                ys = {**full, p: (len(y) * grad)[:, None]}
                rows = []
                changes = 0
                for j, q in enumerate(P):
                    if p == q:
                        rows.append(original[j])
                        continue
                    tr = [v if v.name != p else SimpleNamespace(x=v.x[use], name=p) for v in fold(q)]
                    r = train(tr, ys, ds[q].x)
                    change, m = score(ds[q], r)
                    rows.append(change[0])
                    changes += int((m[0] != ds[q].action).sum())
                o = np.array(rows)
                all, tiny = o.mean(0)
                jackknife.append(
                    dict(
                        task=task,
                        product=p,
                        id=item.ids[ix],
                        old_target=item.d[ix],
                        top=int(ix == np.argmax(abs(item.d) * (~item.y))),
                        reassigned=changes // 2,
                        all14=all,
                        m14=tiny,
                        delta=tiny - ref[1],
                        delta_all=all - ref[0],
                        **{f"effect_{q}": o[j, 1] - original[j, 1] for j, q in enumerate(P)},
                    )
                )
            print(task, p, flush=True)
    table("permutations.csv", comparisons)
    table("deletions.csv", jackknife)
    np.savez_compressed(OUT / "draws.npz", **cache)
    save(
        "summary.json",
        dict(
            source=source,
            repeats=REPEATS,
            products=P,
            fields=["all14", "m14"],
            deletion="Drop one dev normal from training only. Recompute all targets in its product; refit each affected fold. Test sets unaltered.",
            permutation="One common teacher shuffle per training product shared across all 5 folds that use it. Never shuffle test predictions.",
        ),
    )


if __name__ == "__main__":
    main()
