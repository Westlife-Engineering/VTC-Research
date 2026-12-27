"""DOSE3. Cross-independent diagnostics using normal cut-pairs anchored to any one geometry."""

from itertools import product
import numpy as np
from common import save
from scorecard import parents, read, table
from dose.probe import metadata, SIDES, SITES, validation, load, observe, flags


def bootstrap(x):
    dx = x.sum(-1).sum(-1)
    assert dx.shape == (16,)
    ids = np.random.default_rng(6187).integers(0, 16, size=(8192, 16))
    lo, hi = np.quantile(dx[ids].sum(1), (0.025, 0.975))
    return dict(diff=dx.sum(), up=(dx > 0).sum(), down=(dx < 0).sum(), lo=lo, hi=hi)


def main():
    jobs = {read(j)["name"]: j for j in parents()[:-2]}
    coords = metadata(jobs)
    obs = {(name, s): observe(load(j, s), s, name, coords) for name, j in jobs.items() for s in SIDES}
    validation(obs, parents()[-2:])
    responses = {}
    rows = []
    terms = []
    for name, cut, grp in product(jobs, jobs, SITES):
        values = []
        for side in SIDES:
            z = obs[name, side]
            t = obs[cut, side]["fit"].max()
            h, record = flags(z, t, slice(None), SITES[grp])
            values.append(h)
            rows.append(
                dict(path=name, cut=cut, group=grp, side=side, t=t, fit_fp=(z["fit"] > t).sum(), **record)
            )
        responses[name, cut, grp] = values[1].astype(int) - values[0].astype(int)
    for name in jobs:
        for choice in ["local", *jobs]:

            def d(path, grp):
                return responses[path, path if choice == "local" else choice, grp]

            old = d(name, "old")
            new = d(name, "new")
            original = d("raw", "old")
            additional = d("raw", "new")
            for term, x in (
                ("old", old),
                ("new", new),
                ("new_minus_old", new - old),
                ("old_minus_origin", old - original),
                ("new_minus_origin", new - additional),
                ("difference_in_differences", (new - additional) - (old - original)),
            ):
                terms.append(dict(path=name, cut=choice, term=term, **bootstrap(x)))
    table("anchors.csv", rows)
    table("interaction.csv", terms)
    save("summary.json", dict(jobs=jobs, verified=True, prior=parents()[-2:]))


if __name__ == "__main__":
    main()
