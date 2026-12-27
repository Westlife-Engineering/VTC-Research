"""Y03. Compare scores and edit visibility on common supports without using dev masks."""

import json
import numpy as np
from common import OUT, save, sha, parent_file, read_jsonl, expired
from scorecard import parents, read, table
from susceptibility.design import population, center, sites, split, ALL, PATHS
from vision.analyze import reduce

NAMES = ("local", "area", "exact", "loose", "image", "peak2", "mean")
MODELS = ("3B", "7B")
PATH_KEYS = ("small", "upsampled", "native")
CHANGES = ((0, 1, "lattice"), (1, 2, "detail"), (0, 2, "total"))


def area_weights(point, g):
    # Express all boundaries in 1/g native pixels. The support remains 144².
    y, x = point
    left = np.arange(g) * 1024
    ay, ax = [
        np.maximum(0, np.minimum(left + 1024, (c + 72) * g) - np.maximum(left, (c - 72) * g)) / g
        for c in (y, x)
    ]
    area = (ay[:, None] * ax).ravel()
    middle = (left + 512) / g
    iy, ix = [(middle >= c - 72) & (middle < c + 72) for c in (y, x)]
    where = (iy[:, None] & ix).ravel()
    assert where.any() and abs(area.sum() - 144**2) < 1e-8
    return area, where


def scores(maps, point, g):
    area, mask = area_weights(point, g)
    x = maps[..., 1, :]
    # Integrate the highest-scoring physical area equal to one 392 merged cell.
    order = np.argsort(-x, axis=-1, kind="stable")
    weights = area[order]
    room = np.maximum(0, (1024 / 14) ** 2 - (weights.cumsum(-1) - weights))
    use = np.minimum(room, weights)
    assert np.allclose(use.sum(-1), (1024 / 14) ** 2)
    area_top = (np.take_along_axis(x, order, axis=-1) * use).sum(-1) / (1024 / 14) ** 2
    maxima = maps[..., mask].max(-1)
    return np.stack(
        [
            maxima[..., 1],
            area_top,
            maxima[..., 0],
            maxima[..., 2],
            reduce(x, 2 if g == 14 else 6),
            reduce(x, 2),
            (x * area).sum(-1) / area.sum(),
        ],
        -1,
    )


def extract(run, p, model, config, pilot):
    spec = read(run, "design.json")
    assert spec["product"] == p and spec["model"] == model and spec["pilot"] == pilot
    assert spec["refs"] == config["refs"] and spec["base"] == config["base"]
    assert spec["paths"] == list(map(list, PATHS))
    assert spec["stats"] == [r["id"] for r in population(p)[1]]
    rows = read_jsonl(parent_file(run, "records.jsonl"))
    design = [(i, name, k) for i in spec["selected"] for name, k in sites(p, i)]
    if pilot:
        design = design[:3]
    assert [(r["base_i"], r["group"], r["site"]) for r in rows] == design
    points = []
    for r in rows:
        i = r["base_i"]
        assert r["split"] == split(p, i) and r["id"] == spec["base"][i]
        point = center(r["site"], r["group"])
        assert point == (r["cy"], r["cx"])
        assert r["support"][0] > r["support"][1] and r["pixels"] < 1024**2 * 0.0025
        points.append(point)
    x = np.asarray(points)
    out = []
    rankings = []
    for j, (_, side) in enumerate(PATHS):
        expired()
        n = side // 28
        maps = np.load(parent_file(run, f"maps{j}.npy"))
        stats = np.load(parent_file(run, f"stats{j}.npy"))
        assert maps.shape == (len(rows), 3, 3, n * n) and stats.shape == (16, 3, n * n)
        assert all(sha(v.tobytes()) == r["scores"][j] for r, v in zip(rows, maps, strict=True))
        for i in spec["selected"]:
            pieces = maps[[k for k, r in enumerate(rows) if r["base_i"] == i], 0]
            assert np.all(pieces == pieces[:1])
        all_sites = np.zeros((len(rows), 3, 8))
        for label in set(r["group"] for r in rows):
            ix = [ii for ii, r in enumerate(rows) if r["group"] == label]
            for site in range(8):
                _, mask = area_weights(center(site, label), n)
                all_sites[ix, :, site] = maps[ix, :, 1, :][..., mask].max(-1)
        rankings.append(all_sites)
        points_array = np.zeros((len(rows), 5, len(NAMES)))
        for point in set(points):
            ix = np.all(x == point, axis=1)
            z = scores(stats, point, n)
            points_array[ix, :3] = scores(maps[ix], point, n)
            points_array[ix, 3:] = [z.mean(0), z.std(0)]
        assert np.isfinite(points_array).all() and np.all(points_array[:, 4] > 0)
        assert np.array_equal(
            all_sites[np.arange(len(rows)), :, [r["site"] for r in rows]], points_array[:, :3, 0]
        )
        out.append(points_array)
    return (
        [{k: v for k, v in r.items() if k != "scores"} for r in rows],
        np.stack(out, 1),
        np.stack(rankings, 1),
    )


def main():
    feat, *runs = parents()
    cfg = read(feat)
    assert cfg["products"] == list(ALL)
    idx = {(info["product"], info["model"]): run for run in runs if (info := read(run, "design.json"))}
    pilot = read(runs[0], "design.json")["pilot"]
    products = tuple(p for p in ALL if (p, "3B") in idx)
    assert len(idx) == len(runs) == len(products) * 2
    rows, out, risk = [], [], []
    for p in products:
        a, b = [extract(idx[p, k], p, k, cfg["index"][p], pilot) for k in MODELS]
        assert a[0] == b[0]
        rows.extend([dict(product=p, **r) for r in a[0]])
        out.append(np.stack((a[1], b[1]), 1))
        risk.append(np.stack((a[2], b[2]), 1))
    z = np.concatenate(out)
    assert len(z) == len(rows)
    # Freeze all paired outcomes; report only training counts before selection.
    np.save(OUT / "values.npy", z)
    np.save(OUT / "risk.npy", np.concatenate(risk))
    with (OUT / "items.jsonl").open("x") as stream:
        for r in rows:
            print(json.dumps(r), file=stream)
    train = np.array([r["split"] == "train" for r in rows])
    stats = []
    for m, model in enumerate(MODELS):
        for j, path in enumerate(PATH_KEYS):
            for k, name in enumerate(NAMES):
                s = z[train, m, j, :3, k]
                difference = s[:, 1] - np.maximum(s[:, 0], s[:, 2])
                stats.append(
                    dict(
                        model=model,
                        path=path,
                        score=name,
                        n=len(s),
                        won=int((difference > 0).sum()),
                        J=float(difference.mean()),
                        defect=float((s[:, 1] - s[:, 0]).mean()),
                        control=float((s[:, 2] - s[:, 0]).mean()),
                    )
                )
    table("train.csv", stats)
    save(
        "summary.json",
        dict(
            products=products,
            models=MODELS,
            paths=PATH_KEYS,
            heads=NAMES,
            pilot=pilot,
            features=feat,
            n=len(rows),
            train=int(train.sum()),
            sha=sha(z.tobytes()),
            axes=["triplet", "model", "path", "base/defect/control/fit_mu/fit_sd", "score"],
        ),
    )


if __name__ == "__main__":
    main()
