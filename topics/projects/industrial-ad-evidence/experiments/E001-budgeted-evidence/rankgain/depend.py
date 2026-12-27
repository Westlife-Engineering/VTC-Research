"""Exact conditional action decomposition and certificate usage for static scores."""

import numpy as np
from common import expired, parent_file, save
from evidence.verify import groups, mask_cells
from rankgain.collect import TASKS, P
from rankgain.exact import stratified
from rankgain.score import bands
from scorecard import parents, read, table
from smalltower.pairs import cutoff_law
from scale.score import alerts


def decomposition(s, pos, neg, tiny, call):
    strata = bands(s[:, 0])

    def f(g):
        m = stratified(s, neg, pos, call, g).sum(1)
        return np.array([m.mean(), m[tiny].mean()])

    by = strata * 2
    by[neg] += 1
    unique = np.arange(len(s)) + 1 + by.max()
    z0 = f(strata)
    z1 = f(by)
    fixed = by.copy()
    fixed[pos] = unique[pos]
    z2 = f(fixed)
    fixed = by.copy()
    fixed[neg] = unique[neg]
    z3 = f(fixed)
    z = np.where(call, s[:, 1], s[:, 0])
    v = alerts(z[pos, None] > z[neg], 14)
    z4 = np.array([v.mean(), v[tiny].mean()])
    terms = dict(
        observed=z4,
        stratum=z0,
        role=z1,
        p_share=(z2 - z1 + z4 - z3) / 2,
        n_share=(z3 - z1 + z4 - z2) / 2,
        counts=z1 - z0,
        delta=z4 - z0,
    )
    np.testing.assert_allclose(
        terms["p_share"] + terms["n_share"] + terms["counts"], terms["delta"], atol=1e-13
    )
    return {k + suffix: v[i] for k, v in terms.items() for i, suffix in enumerate(("_all", "_tiny"))}


def main():
    source = parents()[0]
    job = read(source)["source"]
    fit = read(source)["fit"]
    names = read(fit)["arms"]
    dec = []
    short = []
    for task, radius in TASKS.items():
        for p in P:
            expired()
            rows, h, g, _ = groups(p)
            n = len(rows)
            pos, neg = g["pos"], g["neg"]
            tiny = g["tiny"][pos]
            micro = pos[tiny]
            path = task + "." + p + ".npz"
            with np.load(parent_file(job, path)) as f:
                s = f["score"]
                loc = f["locations"]
            x, b = s.T
            grid = (14, 14) if task == "qwen" else (20, 56)
            hit = np.stack(
                [
                    np.take_along_axis(mask_cells([rows[i] for i in micro], m), loc[micro, i], 1).any(1)
                    for i, m in enumerate(grid)
                ]
            )
            with np.load(parent_file(source, path)) as f:
                for arm in names:
                    for mode in ("batch", "online"):
                        key = arm + "." + mode
                        use = f[key + ".call"]
                        if arm in ("gain", "pair", "gain_scalar", "utility", "risk", "unit", "boundary"):
                            d = decomposition(s[16:n], pos - 16, neg - 16, tiny, use[16:n])
                            dec.append(dict(task=task, product=p, arm=key, **d))
                        z = f[key + ".score"]
                        np.testing.assert_array_equal(z, np.where(use, b, x))
                        t = z[:16].max()

                        def active(cut, ix):
                            return use[ix] & (x[ix] - radius <= cut) & (x[ix] + radius > cut)

                        live = active(t, slice(None))
                        np.testing.assert_array_equal(np.where(live, b, x) > t, f[key + ".alert"])
                        cuts, mass = cutoff_law(z[neg])
                        open = active(cuts[:, None], micro)
                        y = z[micro] > cuts[:, None]
                        np.testing.assert_array_equal(y, np.where(open, b[micro], x[micro]) > cuts[:, None])
                        observed = np.where(live[micro], hit[1], hit[0])
                        short.append(
                            dict(
                                task=task,
                                product=p,
                                arm=key,
                                paid=use[16:n].sum(),
                                calls=live[16:n].sum(),
                                normals=live[neg].sum(),
                                micro=live[micro].sum(),
                                hit=observed.sum(),
                                alert_hit=(observed & (z[micro] > t)).sum(),
                                joint=(mass @ (y & np.where(open, hit[1], hit[0]))).mean(),
                                exp_tiny=(mass @ open).mean(),
                            )
                        )
    for name, records in (("decomp", dec), ("bound", short)):
        table(name + "-product.csv", records)
        totals = []
        for task in TASKS:
            for arm in sorted({r["arm"] for r in records}):
                part = [r for r in records if r["task"] == task and r["arm"] == arm]
                assert len(part) == 6
                d = dict(task=task, arm=arm)
                for k in part[0]:
                    if k not in ("task", "arm", "product"):
                        a = np.array([r[k] for r in part])
                        d[k] = a.mean() if name == "decomp" or k in ("joint", "exp_tiny") else a.sum()
                totals.append(d)
        table(name + ".csv", totals)
    save(
        "summary.json",
        dict(
            source=source,
            quota="Keep first-score strata counts; then label counts inside strata.",
            decision="A selected row may still skip if the requested threshold is outside its fixed radius. Score unchanged.",
        ),
    )


if __name__ == "__main__":
    main()
