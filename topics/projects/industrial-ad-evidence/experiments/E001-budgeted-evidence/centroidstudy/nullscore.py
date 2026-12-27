"""DINO26b4. Score the counterfactual, source deletion and template parity models."""

import numpy as np
from common import OUT, expired, save, parent_file
from scorecard import parents, read, table
from contrast.score import P
from subpatch.learn import evaluate, aggregate


def main():
    job, primary = parents()[:2]
    cfg = read(job)
    fit = cfg["fit"]
    prior = read(fit)
    assert read(primary)["fit"] == fit
    data = []
    for p in P:
        expired()
        loc = {}
        with np.load(parent_file(fit, p + ".pred.npz")) as baseline:
            for k in ("zero", "warm", "median", *cfg["arms"]):
                loc[k] = baseline[k + ".ix"]
        with np.load(parent_file(job, p + ".pred.npz")) as f:
            for arm in cfg["arms"]:
                loc[arm + ".drop." + p] = loc[arm]
            for k in f:
                if k.endswith(".ix"):
                    loc[k[:-3]] = f[k]
        data.extend(evaluate(prior["fixed"], p, read(prior["index"][p])["ids"], loc))
        with np.load(parent_file(primary, p + ".areas.npz")) as old, np.load(OUT / (p + ".areas.npz")) as cur:
            for k in ("zero", "warm", "median", "VHR", "VH", "HR"):
                np.testing.assert_array_equal(old[k], cur[k])
        print(p, flush=True)
    overall = aggregate(data)
    ranges = []
    for area in (512, 2048):
        chosen = [r for r in overall if r["area"] == area]
        ref = next(r for r in chosen if r["arm"] == "VHR")
        for name in (
            "shuffle",
            "turn",
            *(x + ".drop" for x in cfg["arms"]),
            *(x + ".parity" for x in cfg["arms"]),
        ):
            group = [r for r in chosen if r["arm"].startswith(name)]
            for key in ("early_cover", "m14_cover", "m14_half", "joint", "half"):
                v = np.array([r[key] for r in group])
                ranges.append(
                    dict(
                        area=area,
                        family=name,
                        metric=key,
                        n=len(v),
                        reference=ref[key],
                        mean=v.mean(),
                        low=v.min(),
                        high=v.max(),
                        ge_reference=(v >= ref[key]).sum(),
                    )
                )
    table("groups.csv", data)
    table("macro.csv", overall)
    table("ranges.csv", ranges)
    save("summary.json", dict(controls=job, reference=primary, arms=len(overall) // 2, verified=True))


if __name__ == "__main__":
    main()
