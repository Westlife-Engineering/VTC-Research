"""Y15. Separate physical position and phase in a diagnostic fixed-template baseline."""

import numpy as np
from common import OUT, save, parent_file
from scorecard import read, parents, table
from susceptibility.learning import load, structural, predict, ridge, utility
from susceptibility.allocate import half, bootstrap
from susceptibility.structure import geometry
from susceptibility.design import ALL, GROUPS, center
from susceptibility.outcomes import MODELS


def physical(points):
    v = np.asarray([[geometry(p) for p in row] for row in points])
    assert v.shape[-1] == 17
    return v


def measure(x, y, labels):
    gain = ((half(x) - 0.5) * y).mean(1)
    lo, hi = np.quantile(gain[bootstrap(labels)].mean(1), [0.025, 0.975])
    return dict(
        n=len(y),
        gain=float(gain.mean()),
        lower=lo,
        upper=hi,
        oracle=float(((half(y) - 0.5) * y).mean()),
        wins=int((gain > 0).sum()),
    )


def main():
    outcome, model, prior, repeat = parents()[:4]
    d = load(outcome)
    x = structural(d)["geometry"]
    original = read(model, "models.json")
    coords = np.array([center(j, "seen") for j in range(8)])
    train = d.split == "train"
    choose = d.split == "choose"
    index = np.flatnonzero((d.split == "same") & (d.group == "seen"))
    assert d.ids[index].tolist() == read(repeat)["ids"]
    weight = {}
    reports = []
    with np.load(parent_file(repeat, "paired.npz")) as pairs, np.load(
        parent_file(prior, "predictions.npz")
    ) as f:
        for m, tower in enumerate(MODELS):
            z = utility(d, m, "local")
            y = z[:, :, 2] - z[:, :, 0]
            for label, sl in (("full", slice(None)), ("position", slice(5)), ("phase", slice(5, None))):
                feat = x[:, :, sl]
                model_ = ridge(feat, y, train, choose)
                weight[tower + "." + label] = model_
                pred = predict(feat, model_)
                if label == "full":
                    assert model_ == original[tower + ".total.local.geometry"]
                    assert np.array_equal(half(pred), half(f[tower + ".total.geometry"]))
                for g in GROUPS:
                    for p, mask in (
                        ("same", d.split == "same"),
                        ("transfer", d.split == "transfer"),
                        ("novel", (d.split == "transfer") & (d.base >= 10)),
                        (ALL[4], d.product == ALL[4]),
                        (ALL[5], d.product == ALL[5]),
                    ):
                        sel = mask & (d.group == g)
                        row = measure(pred[sel], y[sel], d.product[sel])
                        reports.append(dict(model=tower, features=label, cohort=p, group=g, **row))
                for case, s in (("joint_plus", 1), ("joint_minus", -1), ("orthogonal", 0)):
                    q = pairs[tower + ".local." + case]
                    points = np.broadcast_to(coords + s * np.array([11, -11]), (len(index), 8, 2))
                    new = predict(physical(points)[:, :, sl], model_)
                    for p, source in (("static", pred[index]), ("recomputed", new)):
                        reports.append(
                            dict(
                                model=tower,
                                features=label,
                                cohort=p,
                                group=case,
                                **measure(source, q, d.product[index])
                            )
                        )
    save("models.json", weight)
    table("diagnostic.csv", reports)
    save(
        "summary.json",
        dict(
            reports=len(reports),
            source=outcome,
            teacher=model,
            cohorts=["same", "transfer", "novel", "plastic_plug", "audiojack", "static", "recomputed"],
        ),
    )


if __name__ == "__main__":
    main()
