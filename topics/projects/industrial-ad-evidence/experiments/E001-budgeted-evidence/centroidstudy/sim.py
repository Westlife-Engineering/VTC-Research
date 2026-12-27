"""Synthetic validation: exclude target product and target template parity simultaneously."""

import sys
import numpy as np
from common import OUT, expired, parent_file, save
from scorecard import read, parents, table
from centroidstudy.base import P, N, SUB, MODELS, reload_data, train, matrix, convert, quantize
from centroidstudy.cheap import solve
from mapfusion.area import covered

CHEAP = ("MA", "MG", "isoMA", "isoMG", "WA", "WG", "MWAG", "plainMA")
AREAS = (512, 2048)


def simulate(d, p, fit, source):
    src = d[p]
    z = src["z"]
    shape = z["tag"].shape
    raw = {k: np.zeros(shape) for k in (*MODELS, *CHEAP)}
    raw.update({k: src["hand"][k] for k in ("zero", "median", "warm")})
    models = {}
    splits = []
    for fold in (0, 1):
        selected = z["base"] % 2 == fold
        assert selected.sum() == 960
        target = set(z["base"][selected])
        for q in P:
            if q != p:
                u = d[q]["z"]
                train_ix = (u["base"] % 2 != fold) & u["near"]
                assert not target.intersection(u["base"][train_ix])
        for key in MODELS:
            b, c, n = train(d, p, key, fold=fold)
            raw[key][selected] = matrix(src["x"], key)[selected] @ b + c
            models[f"{key}.{fold}.weight"] = b
            models[f"{key}.{fold}.bias"] = c
        for key in CHEAP:
            a, b, c = solve(d, p, key, fold)
            raw[key][selected] = a[selected]
            models[f"{key}.{fold}.weight"] = b
            models[f"{key}.{fold}.bias"] = c
        splits.append(
            dict(
                product=p,
                held_parity=fold,
                target_images=selected.sum() // 2,
                target_near=(selected & z["near"]).sum(),
                source_near=n,
            )
        )
        with np.load(parent_file(source, p + ".model.npz")) as old:
            for key in ("VH", "HR", "VHR"):
                for field in ("weight", "bias"):
                    np.testing.assert_array_equal(
                        old[f"{key}.parity{fold}.{field}"], models[f"{key}.{fold}.{field}"]
                    )
    with np.load(parent_file(read(fit)["index"][p], "truth.npz")) as f:
        index, truth = f["index"], f["raster"]
    assert len(index) == 961 and np.all(np.diff(index) > 0)
    moves = {k: quantize(x) for k, x in raw.items()}
    loc = {k: convert(src["ix"], x) for k, x in raw.items()}
    cache = {}

    def count(j, pair):
        key = (j, *pair)
        if key not in cache:
            pixels = truth[index[j] : index[j + 1]]
            cache[key] = covered(pair, N * SUB, pixels, AREAS)
        return cache[key]

    observed = {}
    for k, a in loc.items():
        expired()
        observed[k] = np.stack([count(j, pair) for j, pair in enumerate(a)])
    np.savez_compressed(
        OUT / (p + ".sim.npz"),
        sizes=np.diff(index),
        **{k + ".move": v for k, v in moves.items()},
        **{k + ".area": v for k, v in observed.items()},
    )
    np.savez_compressed(OUT / (p + ".models.npz"), **models)
    print(p, len(cache), flush=True)
    return splits


def main():
    fit, controls = parents()[:2]
    selected = [P[int(j)] for j in sys.argv[1:]]
    d = reload_data(fit)
    rows = []
    for p in selected:
        rows.extend(simulate(d, p, fit, controls))
    table("folds.csv", rows)
    save(
        "summary.json",
        dict(
            fit=fit,
            controls=controls,
            products=selected,
            areas=AREAS,
            arms=(*MODELS, *CHEAP, "zero", "median", "warm"),
        ),
    )


if __name__ == "__main__":
    main()
