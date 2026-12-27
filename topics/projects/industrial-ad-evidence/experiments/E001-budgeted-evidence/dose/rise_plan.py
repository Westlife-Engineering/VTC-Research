"""Multi-product simulated audit and prospective real routes. No actual outcomes."""

import numpy as np
from common import OUT, parent_file, read_jsonl, save
from scorecard import read, parents, table
from contrast.score import P


def stack(job, key):
    a = []
    for p in P:
        with np.load(parent_file(job, p + "." + key + ".npz")) as f:
            a.append({**{k: f[k] for k in f}, "product": np.repeat(p, len(f["raw"]))})
    return {k: np.concatenate([v[k] for v in a]) for k in a[0]}


def agreement(y, x):
    # Within-image paired ordering. Ignore true ties and grant half to predicted ties.
    a = y[:, 0] - y[:, 1]
    b = x[:, 0] - x[:, 1]
    take = a != 0
    if not take.any():
        return 0.0, 0
    return ((1 + np.sign(a[take] * b[take])) / 2).mean(), take.sum()


def corr(x, y):
    if not x.std() or not y.std():
        return None
    return np.corrcoef(x.flatten(), y.flatten())[0, 1]


def audit(s, methods):
    summary = []
    runs = []
    for p in ("all", *P):
        group = np.ones(len(s["sep"]), bool) if p == "all" else s["product"] == p
        for far in (True, False):
            idx = group & ((s["sep"] > 100) == far)
            for k in methods:
                z = s[k][idx]
                rise = s["rise"][idx]
                frac = s["fraction"][idx]
                values = dict(
                    product=p, far=far, method=k, n=len(z), rise_corr=corr(z, rise), frac_corr=corr(z, frac)
                )
                for key, target in [("rise", rise), ("frac", frac), ("active", s["contact"][idx])]:
                    values[key + "_acc"], values[key + "_n"] = agreement(target, z)
                summary.append(values)
            edge = s["edge"][idx]
            for grade in (0, 48, 96, 144):
                if p != "all" and grade:
                    continue
                for loc, sub in [
                    ("intersect", edge == 0),
                    ("within1", (edge > 0) & (edge <= 51.2)),
                    ("beyond1", edge > 51.2),
                    ("beyond100", edge > 100),
                ]:
                    if grade:
                        sub = sub & (s["strength"][idx, None] == grade)
                    if not sub.any():
                        continue
                    take = lambda k: s[k][idx][sub]
                    delta = take("rise")
                    runs.append(
                        dict(
                            product=p,
                            far=far,
                            strength=grade,
                            region=loc,
                            n=len(delta),
                            rise=delta.mean(),
                            median=np.median(delta),
                            raw=take("raw").mean(),
                            baseline=take("clean").mean(),
                            negative=(delta < 0).sum(),
                            gt1=(delta > 1).sum(),
                            predicted=take("full.rise").mean(),
                            distance=take("distance").mean(),
                            edge=take("edge").mean(),
                        )
                    )
    table("synthetic.csv", summary)
    table("regions.csv", runs)


def allocate(score, take, products, ids):
    order = np.lexsort((ids, -score))
    keep = np.zeros(len(ids), bool)
    for p in P:
        part = order[take[order] & (products[order] == p)]
        keep[part[: (len(part) + 1) // 2]] = True
    return keep


def main():
    job, c16 = parents()[:2]
    cfg = read(job)
    methods = ["raw"] + [a + "." + b for a in cfg["heads"] for b in cfg["targets"]]
    audit(stack(job, "synthetic"), methods)
    data = stack(job, "real")
    ids = data["ids"]
    idx = {v: i for i, v in enumerate(ids)}
    records = read_jsonl(parent_file(c16, "predictions.jsonl"))
    subset = np.array([idx[r["id"]] for r in records])
    d = {k: v[subset] for k, v in data.items()}
    early = np.array([r["early"] for r in records])
    far = np.array([r["far"] for r in records])
    assert len(records) == 506 and early.sum() == 168 and far.sum() == 53
    np.testing.assert_array_equal(far, early & (d["sep"] > 100))
    np.testing.assert_allclose(d["sep"], [r["distance"] for r in records], rtol=0, atol=1.0e-9)
    pool = dict(near=early & ~far, far=far)
    scores = dict(farthest=d["sep"], closest=-d["sep"], strong=d["raw"].mean(1), weak=-d["raw"].mean(1))
    for k in methods:
        x = d[k]
        gap = abs(x[:, 0] - x[:, 1])
        scores[k + ".gap"] = gap
        if k in ("raw", "full.rise", "full.contact", "full.fraction"):
            scores[k + ".similar"] = -gap
            scores[k + ".low2"] = -x[:, 1]
            scores[k + ".high2"] = x[:, 1]
    routes = []
    for label, ix in pool.items():
        for name, value in scores.items():
            keep = allocate(value, ix, d["product"], d["ids"])
            routes.append((label, name, keep))
        routes.extend([(label, "all", ix), (label, "none", ix & False)])
    np.savez_compressed(
        OUT / "plans.npz", **d, early=early, far=far, actions=np.stack([r[2] for r in routes])
    )
    save(
        "summary.json",
        dict(
            fit=job,
            freeze=c16,
            methods=methods,
            routes=[(r[0], r[1]) for r in routes],
            primary="full.rise.gap",
            allocation="larger absolute predicted two-peak rise contrast, ceil half per product and distance group",
            total=len(records),
            near=int(pool["near"].sum()),
            far=int(far.sum()),
        ),
    )


if __name__ == "__main__":
    main()
