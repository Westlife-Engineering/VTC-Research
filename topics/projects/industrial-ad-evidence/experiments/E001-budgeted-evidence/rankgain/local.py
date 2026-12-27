"""RANK1e. Within-class neighbors always contain >=3 pieces; item-matched cost controls."""

import numpy as np
from common import OUT, expired, parent_file, save, sha
from evidence.verify import groups
from rankgain.collect import P, TASKS, rank14
from rankgain.fit import choose
from rankgain.group import clocks, fit, targets
from rankgain.refit import REPEATS, load, score, train
from scorecard import parents, read, table
from smalltower.pairs import summarize


def neighbors(d, n):
    ix = np.argsort(d.s[:, 0], kind="stable")
    for y in (True, False):
        subgroup = ix[d.y[ix] == y]
        for k in range(0, len(subgroup), n):
            end = k + n
            if len(subgroup) - end < 3:
                end = len(subgroup)
            block = subgroup[k:end]
            assert len(block) >= 3
            yield block
            if end == len(subgroup):
                break


def labels(d):
    base, meta = targets(d)
    for n in (4, 8):
        mean, other = np.zeros((2, len(d.d)))
        parts = list(neighbors(d, n))
        np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(len(d.d)))
        for ix in parts:
            a = d.d[ix]
            mean[ix] = np.mean(a)
            other[ix] = (a.sum() - a) / (len(ix) - 1)
        base[f"avg{n}"] = mean
        base[f"other{n}"] = other
        base[f"error{n}"] = d.d - mean
    return base, meta


def permutations(ds, n, task):
    ys = {}
    energies = []
    for p, d in ds.items():
        rng = np.random.default_rng(int(sha(f"RANK1/local/{n}/{p}".encode())[:12], 16))
        y = np.zeros((len(d.d), REPEATS))
        parts = list(neighbors(d, n))
        for ix in parts:
            a = d.d[ix]
            y[ix] = a[rng.random((len(ix), REPEATS)).argsort(axis=0)]
        ys[p] = y
        energy = np.sum(labels(d)[0][f"avg{n}"] ** 2) / max(1e-15, np.sum(d.d**2))
        spread = np.array([np.ptp(d.s[ix, 0]) for ix in parts])
        energies.append(
            dict(
                task=task,
                product=p,
                size=n,
                min_size=min(map(len, parts)),
                groups=len(parts),
                span_med=np.median(spread),
                span_max=spread.max(),
                group_l2=energy,
            )
        )
    observed, trials = [], []
    for p, d in ds.items():
        expired()
        ranks = train([ds[q] for q in P if q != p], ys, d.x)
        evals, _ = score(d, ranks)
        trials.append(evals)
        obs, actions = score(d, d.action[None].astype(float))
        np.testing.assert_array_equal(actions[0], d.action)
        observed.append(obs[0])
    draws = np.stack(trials)
    result = []
    for i, field in enumerate(("all14", "m14")):
        orig = np.mean(observed, 0)[i]
        s = draws[:, :, i].mean(0)
        result.append(
            dict(
                task=task,
                size=n,
                field=field,
                observed=orig,
                mean=s.mean(),
                lower=np.quantile(s, 0.025),
                upper=np.quantile(s, 0.975),
                ge=(1 + (s >= orig - 1e-12).sum()) / (1 + REPEATS),
            )
        )
    return result, energies, draws


def main():
    base, ctrl, cost, group = parents()[:4]
    assert read(group)["base"] == base and read(group)["ctrl"] == ctrl
    origin = read(base)["source"]
    times, uuid = clocks(cost)
    report, randomized, influence, draws = [], [], [], {}
    latency = {}
    for task, radius in TASKS.items():
        ds = {p: load(base, task, p) for p in P}
        for k in (4, 8):
            a, b, c = permutations(ds, k, task)
            randomized.extend(a)
            influence.extend(b)
            draws[f"{task}.{k}"] = c
        for p in P:
            expired()
            d = ds[p]
            key = f"{task}.{p}.npz"
            rows, h, g, _ = groups(p)
            n = len(rows)
            dev = slice(16, n)
            with np.load(parent_file(origin, key)) as f:
                x = f["x"]
                head, back = f["score"].T
            model, weights = fit([ds[q] for q in P if q != p], x, labels)
            if task == "qwen":

                def clock(k):
                    return np.array(
                        [
                            [times[p, row["id"], direction, k] for direction in ("forward", "reverse")]
                            for row in rows[16:]
                        ]
                    )

                early, late = clock("b12"), clock("clip12_100.all")
            store = {}

            def evaluate(label, request, r):
                z = np.where(request, np.clip(back, head - r, head + r), head)
                stats, flag, _, m = summarize(z, g, rows)
                t = stats["cut"]
                live = request & (head - r <= t) & (head + r > t)
                np.testing.assert_array_equal(flag, np.where(live, z, head) > t)
                store[label + ".live"] = live
                store[label + ".score"] = z
                report.append(
                    dict(
                        task=task,
                        product=p,
                        arm=label,
                        paid=request[dev].sum(),
                        short=live[dev].sum(),
                        micro=stats["micro"],
                        tp=stats["tp"],
                        fp=stats["fp"],
                        m14=stats["m14"],
                        roc05=stats["roc05"],
                        all14=rank14(z[dev], d.y),
                    )
                )
                if task == "qwen":
                    latency.setdefault(label, []).append(np.where(live[dev, None], late, early))

            with np.load(parent_file(base, key)) as old, np.load(parent_file(group, key)) as prev:
                for mode in ("batch", "online"):
                    for name in ("unit", "boundary", "high", "gain", "risk", "gain_scalar"):
                        label = name + "." + mode
                        evaluate(label, old[label + ".call"], radius)
                    for name, (v, c) in model.items():
                        label = name + "." + mode
                        a = v > c
                        if mode == "batch":
                            for ix in (slice(16), dev, slice(n, None)):
                                a[ix] = choose(v[ix], round(len(v[ix]) / 3))
                        if label in prev:
                            np.testing.assert_array_equal(a, prev[label])
                            continue
                        evaluate(label, a, radius)
            for j in range(1, 5):
                evaluate(f"fixed_{25*j}", np.ones(len(head), dtype=bool), radius * j / 4)
            np.savez_compressed(OUT / key, **weights, **store)
        print(task, flush=True)
    np.savez_compressed(OUT / "draws.npz", **draws)
    table("product.csv", report)
    table("permutations.csv", randomized)
    table("blocks.csv", influence)
    macro = []
    for task in TASKS:
        for arm in sorted({r["arm"] for r in report}):
            rows = [r for r in report if r["task"] == task and r["arm"] == arm]
            assert len(rows) == 6
            r = dict(task=task, arm=arm)
            for k in ("paid", "short", "micro", "tp", "fp", "m14", "roc05", "all14"):
                v = [row[k] for row in rows]
                r[k] = np.mean(v) if k in ("m14", "roc05", "all14") else np.sum(v)
            if task == "qwen":
                ms = np.vstack(latency[arm])
                assert ms.shape == (506, 2)
                r.update(proxy_mean=ms.mean(), proxy_p95=np.percentile(ms, 95))
            macro.append(r)
    table("macro.csv", macro)
    save(
        "summary.json",
        dict(
            group=group,
            source=base,
            cost=cost,
            uuid=uuid,
            permutations=REPEATS,
            timing="Item/path/pass matched T4k proxy without extra selector and host costs. Not end-to-end.",
        ),
    )


if __name__ == "__main__":
    main()
