"""Explain apparent routing reversal without revising any head or route."""

import csv
import numpy as np
from common import parent_file, save
from scorecard import parents, read, table
from contrast.score import P
from dose.rise_plan import stack, agreement


def main():
    score, plan, fit, prior, fixed = parents()[:5]
    assert read(score)["plan"] == plan and read(plan)["fit"] == fit and read(score)["prior"] == prior
    with np.load(parent_file(plan, "plans.npz")) as f:
        d = {k: f[k] for k in f}
    routes = read(plan)["routes"]
    own = {
        r["id"]: r for r in csv.DictReader(parent_file(score, "ownership.csv").open()) if r["rank"] == "2"
    }
    with np.load(parent_file(prior, "local.npz")) as f:
        ids = list(f["ids"][f["far"]])
        a = f["base"][f["far"]]
        b = f["stats"][f["far"][f["early"]], list(f["arms"]).index("ray.vh"), 0]
        h = f["high"][f["far"]]
    assert len(ids) == 29
    records = []
    for i, id in enumerate(ids):
        j = list(d["ids"]).index(id)
        row = own[id]
        take = lambda k: d["actions"][routes.index(["far", k]), j]
        assert d["far"][j] and row["far"] == "True"
        records.append(
            dict(
                id=id,
                product=row["product"],
                raw=d["raw"][j].mean(),
                gap=np.ptp(d["raw"][j]),
                estimated=np.ptp(d["full.rise"][j]),
                distance=d["sep"][j],
                small=take("raw.similar"),
                large=take("raw.gap"),
                model=take("full.rise.gap"),
                at=float(row["fraction"]) > 0,
                occupied=int(row["matched"]) > 0,
                edge=float(row["edge"]),
                vh=a[i, 1],
                ray=b[i, 1],
                high=h[i, 1],
                vh_area=a[i, 0],
                ray_area=b[i, 0],
                high_area=h[i, 0],
            )
        )
    table("cases.csv", records)
    v = {k: np.array([r[k] for r in records]) for k in records[0]}
    summary = []
    for k in ("small", "large", "model", "occupied", "at"):
        for value in (True, False):
            ix = v[k] == value
            r = dict(
                group=k,
                yes=value,
                n=ix.sum(),
                occupied=v["occupied"][ix].sum(),
                at=v["at"][ix].sum(),
                median=np.median(v["gap"][ix]),
                far=(v["edge"][ix] > 100).sum(),
            )
            for rule in ("vh", "ray", "high"):
                r[rule] = v[rule][ix].sum()
                r[rule + "_cover"] = v[rule + "_area"][ix].mean()
            for p, q in [("vh", "ray"), ("ray", "high"), ("vh", "high")]:
                delta = v[q][ix] - v[p][ix]
                r[p + q + "_up"] = (delta > 0).sum()
                r[p + q + "_down"] = (delta < 0).sum()
                r[p + q + "_cover_down"] = (v[q + "_area"][ix] < v[p + "_area"][ix]).sum()
            summary.append(r)
    table("change.csv", summary)
    synth = stack(fit, "synthetic")
    real = stack(fit, "real")
    early = np.zeros(len(synth["base"]), bool)
    diff = 0
    for p in P:
        with np.load(parent_file(fixed, p + ".npz")) as f:
            threshold = f["mean.score"][:16].max() + 1.5
            x = f["280b12.score"]
        realx = real["raw"][real["product"] == p].mean(1)
        diff = max(diff, abs(realx - x).max())
        test = d["product"] == p
        np.testing.assert_array_equal(d["early"][test], d["raw"][test].mean(1) > threshold)
        early[synth["product"] == p] = synth["raw"][synth["product"] == p].mean(1) > threshold
    tab = []
    for gate in ("all", "early"):
        for far in (True, False):
            group = ((synth["sep"] > 100) == far) & (early if gate == "early" else True)
            for p in ["all", *P]:
                take = group if p == "all" else group & (synth["product"] == p)
                if not take.any():
                    continue
                frac = synth["fraction"][take]
                contact = synth["contact"][take]
                r = dict(
                    product=p,
                    gate=gate,
                    far=far,
                    n=take.sum(),
                    both=(contact.sum(1) == 2).sum(),
                    none=(contact.sum(1) == 0).sum(),
                    second=contact[:, 1].sum(),
                )
                for key in ("raw", "full.rise", "full.contact", "local.rise"):
                    values = synth[key][take]
                    for suffix, v in [("contact", contact), ("fraction", frac)]:
                        r[key + "_" + suffix], r[suffix + "_n"] = agreement(v, values)
                tab.append(r)
    table("gate.csv", tab)
    save(
        "summary.json",
        dict(
            score=score,
            plan=plan,
            fit=fit,
            source=prior,
            fixed=fixed,
            early=int(early.sum()),
            max_diff=diff,
            real_early_equal=True,
        ),
    )


if __name__ == "__main__":
    main()
