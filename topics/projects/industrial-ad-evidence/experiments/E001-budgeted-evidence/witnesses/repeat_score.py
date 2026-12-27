"""DINO28d3. Test normal-only selection on other normals, then independent dev outcomes."""

import numpy as np
from common import OUT, expired, parent_file, save
from contrast.score import P
from scorecard import read, parents, table
from evidence.verify import groups
from witnesses.repeat import evaluate_half
from witnesses.trace import FOCUS
from witnesses.transitions import probability


def run(p, job, analysis):
    rows, h, g, refs = groups(p)
    prior = read(job)["baseline"]
    assert [r["id"] for r in rows + h] == read(prior, p + ".json")["ids"]
    with np.load(parent_file(prior, p + ".npz")) as f:
        base = f["raw"][254]
    with np.load(parent_file(job, p + ".npz")) as f:
        data = {k: f[k] for k in ("raw", "raised", "blocked")}
    neg = g["neg"]
    tiny = g["pos"][g["tiny"][g["pos"]]]
    m = lambda raw, idx: probability((raw[:, tiny, None] > raw[:, None, idx]).sum(-1), len(idx)).mean(1)
    idx = neg[neg != FOCUS[p][0]] if p in FOCUS else neg
    full = m(base[None], neg)[0]
    alt = m(base[None], idx)[0]
    report = []
    cache = {}
    for r in range(2):
        expired()
        raw = data["raw"][r]
        lift = raw - base
        z = lift[:, :16]
        affected = data["raised"][r, :, :16]
        options = dict(max=z, total=z, occupied=affected, users=affected > 0, peak=data["blocked"][r, :, :16])
        stats = evaluate_half(z, options)

        def diag(weights, method, fold, extra):
            v = lift[:, neg]
            u = lift[:, tiny]
            top = weights.argmax()
            out = dict(
                product=p,
                radius=r,
                method=method,
                fold=fold,
                modal=top,
                mass=weights[top],
                concentration=weights @ weights,
                spread=(weights > 1e-12).sum(),
                training=weights @ z.max(1),
                training_mean=weights @ z.mean(1),
                dev=weights @ v.max(1),
                dev_mean=weights @ v.mean(1),
                dev_nonzero=weights @ (v > 0).mean(1),
                dev_any=weights @ (v.max(1) > 0),
                tiny=weights @ u.max(1),
                tiny_mean=weights @ u.mean(1),
                tiny_nonzero=weights @ (u > 0).mean(1),
                m14=weights @ expected,
                delta=weights @ (expected - full),
                omit_delta=weights @ (omitted - alt),
                control=weights @ normal,
                query=weights @ defect,
            )
            report.append(dict(**out, **extra))

        with np.load(parent_file(analysis, p + f".r{r}.npz")) as f:
            expected = f["m14"]
            normal = f["n_only"]
            defect = f["q_only"]
        np.testing.assert_allclose(m(raw, neg), expected, atol=1e-13)
        omitted = m(raw, idx)
        for method, v in stats.items():
            for f, key in ((8, "weight"), (16, "full")):
                w = v[key]
                diag(
                    w,
                    method,
                    f,
                    {k: a for k, a in v.items() if k not in ("weight", "full")} if f == 8 else {},
                )
                cache[f"{r}.{method}.{f}"] = w
        diag(
            np.full(len(raw), 1 / len(raw)), "blind", 0, dict(held_mean=z.mean(), held_nonzero=(z > 0).mean())
        )
        print(p, r, flush=True)
    np.savez_compressed(OUT / (p + ".npz"), **cache)
    return report


def main():
    job, analysis = parents()[:2]
    assert read(analysis)["job"] == job
    info = [a for p in P for a in run(p, job, analysis)]
    summary = []
    for r, key, n in dict.fromkeys((a["radius"], a["method"], a["fold"]) for a in info):
        v = [a for a in info if (a["radius"], a["method"], a["fold"]) == (r, key, n)]
        assert len(v) == 6
        d = np.array([a["delta"] for a in v])
        out = dict(
            radius=r,
            method=key,
            fold=n,
            worse=(d < -1e-12).sum(),
            better=(d > 1e-12).sum(),
            loo_min=(d.sum() - d.max()) / 5,
            loo_max=(d.sum() - d.min()) / 5,
        )
        for k in v[0]:
            if k in ("product", "modal", *out):
                continue
            out[k] = np.mean([a[k] for a in v])
        summary.append(out)
    table("by.csv", info)
    table("macro.csv", summary)
    save("summary.json", dict(job=job, analysis=analysis, folds=12870, ties="fractional", verified=True))


if __name__ == "__main__":
    main()
