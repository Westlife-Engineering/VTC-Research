"""Report per-peak target error conditional on near, and unconditional two-peak area."""

import numpy as np
import csv
from common import parent_file, save
from contrast.score import P
from mapfusion.subpixel import SUB
from scorecard import parents, read, table


def main():
    jobs = parents()[:3]
    source = read(jobs[0])
    fit = source["fit"]
    idx = {p: j for j in jobs for p in read(j)["products"]}
    assert set(idx) == set(P)
    assert all(read(job)["fit"] == fit and read(job)["arms"] == source["arms"] for job in jobs)

    def load(p):
        with np.load(parent_file(idx[p], p + ".sim.npz")) as f:
            d = {k: f[k] for k in f}
        with np.load(parent_file(fit, p + ".features.npz")) as f:
            for key in (
                "base",
                "site",
                "shape",
                "area",
                "strength",
                "phase",
                "near",
                "rel",
                "tag",
                "rank",
                "contact",
            ):
                d[key] = f[key]
        meta = list(csv.DictReader(parent_file(read(fit)["index"][p], "metadata.csv").open()))
        np.testing.assert_array_equal(d["sizes"], [int(x["changed"]) for x in meta])
        assert np.all((d["sizes"] > 0) & (d["sizes"] <= d["area"][::2]))
        for arm in source["arms"]:
            assert np.all(d[arm + ".area"] <= d["sizes"][:, None])
        return d

    entries = [load(p) for p in P]
    z = {k: np.concatenate([v[k] for v in entries]) for k in entries[0]}
    n = len(z["sizes"])
    assert n == 5760
    strata = dict(all=np.ones(n, bool))
    for key in ("shape", "area", "strength"):
        v = z[key][::2]
        for value in np.unique(v):
            strata[f"{key}.{value}"] = v == value
    rows = []
    for k in np.unique(z["area"]):
        active = z["sizes"][z["area"][::2] == k]
        rows.append(
            dict(nominal=k, min=active.min(), max=active.max(), n=len(active), partial=(active != k).sum())
        )
    table("size.csv", rows)
    q = z["phase"][::2]
    strata.update(center=q < 0.25, middle=(q >= 0.25) & (q < 0.4), edge=q >= 0.4)
    count = z["near"].reshape(-1, 2).sum(-1)
    for k in range(3):
        strata[f"near.{k}"] = count == k
    for j, p in enumerate(P):
        strata[p] = np.arange(n) // 960 == j
    for j in range(2):
        strata[f"parity.{j}"] = z["base"][::2] % 2 == j
    peak = []
    images = []
    for arm in source["arms"]:
        y = z[arm + ".move"] / SUB
        dist = np.linalg.norm(y - z["tag"], axis=1)
        raw = np.linalg.norm(y - z["rel"], axis=1)
        for name, sub in strata.items():
            selected = z["near"] & np.repeat(sub, 2)
            central = np.abs(z["rel"]).max(1) <= 0.5
            for part, mask in (
                ("all", selected),
                ("inside", selected & central),
                ("outside", selected & ~central),
                ("first", selected & (z["rank"] == 0)),
                ("second", selected & (z["rank"] == 1)),
            ):
                if mask.any():
                    peak.append(
                        dict(
                            arm=arm,
                            stratum=name,
                            target=part,
                            n=mask.sum(),
                            mean_error=dist[mask].mean(),
                            within_quarter=(dist[mask] <= 0.25).mean(),
                            unclipped=raw[mask].mean(),
                        )
                    )
            for j, budget in enumerate(source["areas"]):
                sizes = z["sizes"][sub]
                x = z[arm + ".area"][sub, j]
                m = z["median.area"][sub, j]
                v = z["VHR.area"][sub, j]
                images.append(
                    dict(
                        arm=arm,
                        stratum=name,
                        budget=budget,
                        n=len(x),
                        contact=(z["contact"].reshape(-1, 2)[sub].any(1)).mean(),
                        at_least_one_near=(count[sub] > 0).mean(),
                        coverage=(x / sizes).mean(),
                        hit=(x > 0).mean(),
                        half=(2 * x >= sizes).mean(),
                        vs_median=((x - m) / sizes).mean(),
                        vs_full=((x - v) / sizes).mean(),
                        up=(x > m).sum(),
                        down=(x < m).sum(),
                    )
                )
    table("peaks.csv", peak)
    table("images.csv", images)
    save("summary.json", dict(jobs=idx, n=n, near=int(z["near"].sum()), verified=True))


if __name__ == "__main__":
    main()
