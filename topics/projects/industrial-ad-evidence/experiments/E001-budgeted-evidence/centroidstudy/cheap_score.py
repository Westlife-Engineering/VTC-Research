"""Equal-area evaluation of precomputed local-only alternatives."""

import numpy as np
from common import save, parent_file, expired, OUT
from scorecard import read, parents, table
from subpatch.learn import evaluate, aggregate
from contrast.score import P


def main():
    cheap, primary = parents()[:2]
    cfg = read(cheap)
    fit = cfg["fit"]
    prior = read(fit)
    assert read(primary)["fit"] == fit
    data = []
    for p in P:
        expired()
        loc = {}
        with np.load(parent_file(fit, p + ".pred.npz")) as f:
            for k in ("zero", "warm", "median", "VHR", "VH", "HR"):
                loc[k] = f[k + ".ix"]
        with np.load(parent_file(cheap, p + ".pred.npz")) as f:
            for k in cfg["arms"]:
                loc[k] = f[k + ".ix"]
        np.testing.assert_array_equal(loc["TDMWGA"], loc["HR"])
        data.extend(evaluate(prior["fixed"], p, read(prior["index"][p])["ids"], loc))
        with np.load(parent_file(primary, p + ".areas.npz")) as old, np.load(OUT / (p + ".areas.npz")) as cur:
            for k in ("zero", "warm", "median", "VHR", "VH", "HR"):
                np.testing.assert_array_equal(old[k], cur[k])
    table("groups.csv", data)
    table("macro.csv", aggregate(data))
    save("summary.json", dict(cheap=cheap, real=primary, verified=True))


if __name__ == "__main__":
    main()
