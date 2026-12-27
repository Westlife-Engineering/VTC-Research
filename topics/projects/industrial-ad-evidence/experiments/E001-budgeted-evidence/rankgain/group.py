"""RANK1e. Decompose supervision; replay measured paths by exact item and pass."""

import numpy as np
from accelerated.verify import exclusive
from common import OUT, expired, parent_file, read_jsonl, save
from evidence.policy import ridge
from evidence.verify import groups
from rankgain.collect import RATE, TASKS, P, rank14
from rankgain.fit import choose
from rankgain.refit import load
from rankgain.score import bands
from scorecard import read, parents, table
from smalltower.pairs import summarize


def targets(d):
    a = d.d
    head = d.s[:, 0]
    group = bands(head)
    classes = d.y.astype(int)

    def conditional(g):
        sums = np.bincount(g, weights=a)[g]
        n = np.bincount(g)[g]
        return sums / n, (sums - a) / np.maximum(n - 1, 1), n

    mix, loo, n = conditional(2 * group + classes)
    wide = conditional(2 * (group // 3) + classes)[0]
    simple = conditional(group)[0]
    pooled = conditional(classes)[0]
    return dict(
        gain=a,
        band_class=mix,
        residual=a - mix,
        without_self=loo,
        wide=wide,
        band_only=simple,
        class_only=pooled,
        net_class=mix - simple,
        prior=np.sign(a),
        risk=classes,
    ), dict(
        n=len(a),
        singleton=(n == 1).sum(),
        mass_single=np.abs(a[n == 1]).sum() / max(1e-15, np.abs(a).sum()),
        group_l2=np.sum(mix**2) / max(np.sum(a**2), 1e-15),
    )


def fit(train, X, target_fn=targets):
    x = np.vstack([d.x for d in train])
    w = np.concatenate([np.full(len(d.x), 1 / len(d.x)) for d in train])
    values = [target_fn(d)[0] for d in train]
    names = list(values[0])
    y = np.vstack([np.column_stack([v[k] for k in names]) for v in values])
    mu, sd, b, beta = ridge(x, y, w)
    predict = lambda x: ((x - mu) / sd) @ beta + b
    priority = predict(x)
    cuts = []
    out = {}
    for k, u, v in zip(names, priority.T, predict(X).T, strict=True):
        ix = np.argsort(u, kind="stable")
        c = u[ix[np.searchsorted(np.cumsum(w[ix]) / w.sum(), 1.0 - RATE)]]
        cuts.append(c)
        out[k] = (v, c)
    np.testing.assert_allclose(out["gain"][0], out["band_class"][0] + out["residual"][0], atol=2e-13)
    return out, dict(names=names, cuts=cuts, mu=mu, sd=sd, offset=b, beta=beta)


def clocks(job):
    uuid, _ = exclusive(job)
    stored = {}
    for r in read_jsonl(parent_file(job, "latency.jsonl")):
        if r["phase"] == "warm":
            continue
        pair = r["product"], r["id"], r["phase"], r["label"]
        assert pair not in stored
        stored[pair] = r["ms"]
    return stored, uuid


def main():
    base, ctrl, cost = parents()[:3]
    assert read(ctrl)["source"] == base
    origin = read(base)["source"]
    stored, uuid = clocks(cost)
    report = []
    descriptions = []
    times = {}
    for task, radius in TASKS.items():
        ds = {p: load(base, task, p) for p in P}
        for p in P:
            expired()
            _, diag = targets(ds[p])
            descriptions.append(dict(task=task, product=p, **diag))
            key = task + "." + p + ".npz"
            with np.load(parent_file(origin, key)) as f:
                x = f["x"]
                s = f["score"]
            pred, model = fit([ds[q] for q in P if q != p], x)
            rows, h, g, _ = groups(p)
            n = len(rows)
            dev = slice(16, n)
            if task == "qwen":

                def time(k):
                    return np.array(
                        [
                            [stored[p, r["id"], direction, k] for direction in ("forward", "reverse")]
                            for r in rows[16:]
                        ]
                    )

                early = time("b12")
                late = time("clip12_100.all")
                for k in ("b12", "b14", "b12_14", "tri12.need", "clip12_100.need", "clip12_100.all"):
                    times.setdefault(k, []).append(time(k))
            keep = {}
            with np.load(parent_file(base, key)) as old:
                for name, (v, c) in pred.items():
                    for mode in ("online", "batch"):
                        a = v > c
                        if mode == "batch":
                            for ix in (slice(16), dev, slice(n, None)):
                                a[ix] = choose(v[ix], round(RATE * len(v[ix])))
                        label = name + "." + mode
                        if name in ("gain", "risk"):
                            np.testing.assert_array_equal(a, old[label + ".call"])
                        keep[label] = a
                        z = np.where(a, s[:, 1], s[:, 0])
                        stats, flag, beats, m = summarize(z, g, rows)
                        t = stats["cut"]
                        live = a & (s[:, 0] - radius <= t) & (s[:, 0] + radius > t)
                        np.testing.assert_array_equal(flag, np.where(live, s[:, 1], s[:, 0]) > t)
                        delta = (a != old["gain." + mode + ".call"])[dev]
                        report.append(
                            dict(
                                task=task,
                                product=p,
                                arm=label,
                                paid=a[dev].sum(),
                                short=live[dev].sum(),
                                changed=delta.sum(),
                                micro=stats["micro"],
                                tp=stats["tp"],
                                fp=stats["fp"],
                                m14=stats["m14"],
                                roc05=stats["roc05"],
                                all14=rank14(z[dev], ds[p].y),
                            )
                        )
                        if task == "qwen":
                            times.setdefault(label, []).append(np.where(live[dev, None], late, early))
            np.savez_compressed(OUT / key, **keep, **model)
    table("product.csv", report)
    table("dependence.csv", descriptions)
    macro = []
    for task in TASKS:
        for arm in sorted({r["arm"] for r in report}):
            rows = [r for r in report if r["task"] == task and r["arm"] == arm]
            assert len(rows) == 6
            d = dict(task=task, arm=arm)
            for k in ("paid", "short", "changed", "micro", "tp", "fp", "m14", "roc05", "all14"):
                a = np.array([r[k] for r in rows])
                d[k] = a.mean() if k in ("m14", "roc05", "all14") else a.sum()
            macro.append(d)
    table("macro.csv", macro)
    timing = []
    for arm, arr in times.items():
        ms = np.vstack(arr)
        assert ms.shape == (506, 2)
        timing.append(
            dict(
                arm=arm,
                source="proxy" if arm.split(".")[-1] in ("batch", "online") else "T4k",
                mean=ms.mean(),
                p95=np.percentile(ms, 95),
                p50=np.median(ms),
                forward=ms[:, 0].mean(),
                reverse=ms[:, 1].mean(),
            )
        )
    table("proxy.csv", timing)
    save(
        "summary.json",
        dict(
            base=base,
            ctrl=ctrl,
            cost=cost,
            uuid=uuid,
            scope="Substitute same-product, same-id, same-pass b12 and clip12_100.all T4k times. Additional policy and host decisions unmeasured.",
        ),
    )


if __name__ == "__main__":
    main()
