"""Counterfactual removal is measured against the same expanded support, with and without the old slots."""

import numpy as np
from common import OUT, expired, parent_file, save
from contrast.score import P
from evidence.verify import groups
from peakspace.peaks import select
from reservoir.distances import extension
from scorecard import parents, read, table
from witnesses.sparse import remove, replace, insert
from witnesses.local_score import score
from witnesses.local_retrieve import FROZEN
from witnesses.trace import FOCUS


def cube(job, p, rows, refs):
    cfg = read(job, p + ".json")
    assert cfg["ids"] == [r["id"] for r in rows]
    assert cfg["refs"] == [r["id"] for r in refs + extension(read(job)["pool"], p)]
    x = np.load(parent_file(job, p + ".npy"), mmap_mode="r")
    assert list(x.shape) == cfg["shape"]
    return x[64:]


def apply(p, job, repeat, old, results):
    rows, h, g, refs = groups(p)
    local = read(old)["local"]
    source = read(local)["source"]
    f = cube(job, p, rows + h, refs)
    with np.load(parent_file(source, p + ".npz")) as t:
        orig = t["dist"]
    np.testing.assert_array_equal(orig, f[:, :8].transpose(0, 2, 1))
    with np.load(parent_file(local, p + ".npz")) as t:
        within, coords = t["within"], t["coords"]
    with np.load(parent_file(old, p + ".npz")) as t:
        oldscore = t["raw"]
    with np.load(parent_file(repeat, p + ".npz")) as t:
        policies = {k: t[k] for k in t}
    added = f[:, 8:].min(1)
    original = orig.min(2)
    full = np.minimum(added, original)
    readout = select(full, 20, "g2")
    both = readout.score
    base = select(original, 20, "g2").score
    tiny = g["pos"][g["tiny"][g["pos"]]]
    target = FOCUS.get(p, (None,))[0]
    frozen = [j * 400 + y * 20 + x for j, y, x in FROZEN.get(p, [])]
    checks = 0
    store = {"full": both, "base": base}
    for r in (0, 1):
        ids = sorted(set(frozen + [policies[f"{r}.max.16"].argmax()]))
        extra = []
        perturb = []
        for i in range(len(f)):
            expired()
            data, u = remove(orig[i], coords[i], within[i], r, 20)
            np.testing.assert_array_equal(data["raw"], oldscore[r, :, i])
            slot, q, v = u
            pred, peaks = insert(full[i], readout.positions[i], 20, slot, q, np.minimum(v, added[i, q]), 3200)
            assert (pred >= both[i]).all()
            extra.append(pred)
            dense = np.stack([replace(original[i], u, k) for k in ids])
            s = select(np.minimum(dense, added[i]), 20, "g2")
            np.testing.assert_array_equal(s.score, pred[ids])
            np.testing.assert_array_equal(s.positions, peaks[ids])
            checks += len(ids)
            perturb.append(dense)
        extra = np.stack(extra, axis=1)
        perturb = np.stack(perturb, axis=1)
        store[f"{r}.expanded"] = extra
        args = dict(product=p, radius=r)
        for count, cur, values in ((8, base, oldscore[r]), (64, both, extra)):
            stats = score(values, cur, g, tiny, len(rows))
            lift = values - cur
            choices = {k: v for k, v in policies.items() if k.startswith(str(r) + ".")}
            choices[f"{r}.uniform.0"] = np.full(3200, 1 / 3200)
            for nm, w in choices.items():
                _, method, n = nm.split(".")
                results["summary"].append(
                    dict(
                        **args,
                        count=count,
                        method=method,
                        fold=n,
                        affected=(abs(stats["delta"]) > 1e-12).sum(),
                        worst=stats["delta"].min(),
                        worst_key=stats["delta"].argmin(),
                        dev_lift=w @ lift[:, g["neg"]].max(1),
                        tiny_lift=w @ lift[:, tiny].max(1),
                        **{
                            k: w @ stats[k]
                            for k in ("m14", "delta", "gain", "loss", "micro_delta", "fp_delta")
                        },
                    )
                )
        # Same pair of reference sets in each comparison. Deliberately no selection of the extra item.
        for j, x in [(0, None), *[(j, f[:, j]) for j in range(8, 64)], (64, added)]:
            control = original if x is None else np.minimum(original, x)
            s = select(control, 20, "g2").score
            arm = np.stack([select(u if x is None else np.minimum(u, x), 20, "g2").score for u in perturb])
            stats = score(arm, s, g, tiny, len(rows))
            for it, k in enumerate(ids):
                results["contrast"].append(
                    dict(
                        **args,
                        key=k,
                        fixed=int(k in frozen),
                        added=j,
                        raw_focus=s[target] if target is not None else None,
                        lift_focus=arm[it, target] - s[target] if target is not None else None,
                        dev_lift=(arm[it] - s)[g["neg"]].max(),
                        tiny_lift=(arm[it] - s)[tiny].max(),
                        **{key: v[it] for key, v in stats.items()},
                    )
                )
    np.savez_compressed(OUT / (p + ".npz"), **store)
    print(p, checks, flush=True)
    return checks


def main():
    job, repeat, old = parents()[:3]
    results = dict(summary=[], contrast=[])
    checks = sum(apply(p, job, repeat, old, results) for p in P)
    macro = []
    for r, m, n, count in dict.fromkeys(
        (v["radius"], v["method"], v["fold"], v["count"]) for v in results["summary"]
    ):
        values = [
            v
            for v in results["summary"]
            if (v["radius"], v["method"], v["fold"], v["count"]) == (r, m, n, count)
        ]
        assert len(values) == 6
        rec = dict(radius=r, method=m, fold=n, count=count)
        for k in (
            "affected",
            "worst",
            "dev_lift",
            "tiny_lift",
            "m14",
            "delta",
            "gain",
            "loss",
            "micro_delta",
            "fp_delta",
        ):
            a = np.asarray([v[k] for v in values])
            rec[k] = a.sum() if k in ("affected", "micro_delta", "fp_delta") else a.mean()
        macro.append(rec)
    results["macro"] = macro
    paired = []
    ctr = results["contrast"]
    for p, r, k in dict.fromkeys((v["product"], v["radius"], v["key"]) for v in ctr):
        a = [v for v in ctr if (v["product"], v["radius"], v["key"]) == (p, r, k)]
        assert len(a) == 58
        row = dict(product=p, radius=r, key=k, fixed=a[0]["fixed"])
        for key in ("delta", "lift_focus", "dev_lift", "tiny_lift"):
            if a[0][key] is None:
                continue
            v = np.array([q[key] for q in a[1:-1]])
            row.update(
                {
                    key + "_old": a[0][key],
                    key + "_full": a[-1][key],
                    key + "_one": v.mean(),
                    key + "_min": v.min(),
                    key + "_max": v.max(),
                    key + "_zero": (abs(v) < 1e-12).sum(),
                }
            )
        paired.append(row)
    results["paired"] = paired
    for k, v in results.items():
        table(k + ".csv", v)
    save("summary.json", dict(job=job, repeat=repeat, old=old, verified=True, dense=checks))


if __name__ == "__main__":
    main()
