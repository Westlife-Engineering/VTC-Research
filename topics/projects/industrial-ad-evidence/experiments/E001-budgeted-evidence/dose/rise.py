"""DOSE6. Learn the edit response at a selected peak using only the edited observation."""

import csv
import numpy as np
from common import OUT, parent_file, save, expired
from scorecard import read, parents
from contrast.score import P
from subpatch.features import features, ridge
from peakspace.peaks import select

N = 20
WIDTH = 1024 / N
TARGETS = ("rise", "fraction", "contact", "proximity", "swap", "shuffle", "other")
HEADS = ("full", "local", "score")


def geometry(pos, pixels):
    """Nearest physical distances. Direct overlap uses original pixel centers."""
    yx = (np.stack(np.divmod(pos, N), -1) + 0.5) * WIDTH
    pix = np.stack(np.divmod(pixels, 1024), -1) + 0.5
    diff = np.abs(yx[:, None] - pix[None])
    center = np.linalg.norm(diff, axis=2).min(1)
    edge = np.linalg.norm(np.maximum(0.0, diff - 0.5 * WIDTH), axis=2).min(1)
    hit = (2 * pix.astype(int) + 1) * N // 2048
    at = hit[:, 0] * N + hit[:, 1]
    fraction = (pos[:, None] == at).mean(1)
    np.testing.assert_array_equal(edge == 0, fraction > 0)
    return center, edge, fraction


def current(data, cfg):
    pos, hand, v = features(data, slice(2), cfg["mu"], cfg["sd"])
    field = data["field"]
    np.testing.assert_array_equal(select(field, N, "g2").positions, pos)
    score = (np.take_along_axis(field, pos, axis=1).astype(float) - cfg["mu"]) / cfg["sd"]
    local = np.column_stack(
        (score.reshape(-1), v["normalized"], v["neighbors"], hand["median"], hand["warm"])
    )
    full = np.column_stack((local, v["values3"]))
    sep = np.linalg.norm(np.diff(np.stack(np.divmod(pos, N), 2), axis=1), axis=2)[:, 0] * WIDTH
    return dict(pos=pos, raw=score, sep=sep), dict(full=full, local=local, score=local[:, :1])


def examples(job):
    cfg = read(job)
    load = lambda k: np.load(parent_file(job, k + ".npz"))
    assert cfg["inactive"] == 0 and not set(cfg["ids"]) & set(cfg["bases"])
    with load("edited") as f:
        z, x = current(f, cfg)
    with load("real") as f:
        test, inputs = current(f, cfg)
    with load("clean") as f:
        c = f["field"].astype(float)
    meta = list(csv.DictReader(parent_file(job, "metadata.csv").open()))
    for k in ("base", "site", "strength", "area"):
        z[k] = np.array([int(r[k]) for r in meta])
    z["shape"] = np.array([r["shape"] for r in meta])
    assert [r["id"] for r in meta] == [cfg["bases"][i] for i in z["base"]]
    np.testing.assert_array_equal(z["base"], np.repeat(np.arange(16), 60))
    np.testing.assert_allclose(
        z["raw"].mean(1) * cfg["sd"] + cfg["mu"], [float(r["raw"]) for r in meta], atol=1.0e-7, rtol=0.0
    )
    with load("truth") as f:
        idx, r = f["index"], f["raster"]
        z["distance"], z["edge"], z["fraction"] = np.transpose(
            np.stack(
                [geometry(pos, r[a:b]) for pos, a, b in zip(z["pos"], idx[:-1], idx[1:], strict=True)]
            ),
            (1, 0, 2),
        )
    z["clean"] = (np.take_along_axis(c[z["base"]], z["pos"], axis=1) - cfg["mu"]) / cfg["sd"]
    z["rise"] = z["raw"] - z["clean"]
    z["other"] = (
        z["raw"] - (np.take_along_axis(c[(z["base"] + 2) % 16], z["pos"], axis=1) - cfg["mu"]) / cfg["sd"]
    )
    z["contact"] = (z["fraction"] > 0).astype(float)
    z["proximity"] = np.exp(-z["distance"] / WIDTH)
    z["swap"] = z["rise"][:, ::-1]
    test["ids"] = np.array(cfg["ids"])
    return z, x, test, inputs


def fit(all_, product, fold):
    predict = fold < 0
    examples = []
    targets = []
    for p, (z, x, _, _) in all_.items():
        if p == product:
            continue
        take = np.flatnonzero((z["base"] % 2 != fold))
        ix = np.arange(len(take))
        # Null keeps product, rank, template family and nominal strength.
        dest = ix.copy()
        for s in np.unique(z["strength"]):
            for shape in np.unique(z["shape"]):
                k = ix[(z["strength"][take] == s) & (z["shape"][take] == shape)]
                dest[k] = np.roll(k, len(k) // 2)
        assert (dest != ix).all()
        y = np.stack(
            [z[key][take] if key != "shuffle" else z["rise"][take[dest]] for key in TARGETS], axis=-1
        )
        targets.append(y.reshape(-1, len(TARGETS)))
        examples.append(
            {k: v.reshape(len(z["base"]), 2, -1)[take].reshape(2 * len(take), -1) for k, v in x.items()}
        )
    pred = {}
    params = {}
    for head in HEADS:
        x = np.vstack([d[head] for d in examples])
        b, w = ridge(x, np.vstack(targets))
        params[head + ".matrix"] = b
        params[head + ".bias"] = w
        t = all_[product][3 if predict else 1][head]
        y = (t @ b + w).reshape(-1, 2, len(TARGETS))
        for j, k in enumerate(TARGETS):
            pred[head + "." + k] = y[:, :, j]
    return pred, params


def main():
    index = read(parents()[0])["index"]
    data = {p: examples(index[p]) for p in P}
    for p, (z, x, real, _) in data.items():
        expired()
        params = {}
        for fold in (0, 1, -1):
            pred, coeff = fit(data, p, fold)
            params.update({str(fold) + "." + k: v for k, v in coeff.items()})
            if fold < 0:
                real.update(pred)
            else:
                cond = z["base"] % 2 == fold
                for k, v in pred.items():
                    z.setdefault(k, np.full_like(v, np.nan))[cond] = v[cond]
        for suffix, d in (("synthetic", z), ("real", real), ("weights", params)):
            assert all(np.isfinite(a).all() for a in d.values() if a.dtype.kind == "f")
            np.savez_compressed(OUT / (p + "." + suffix + ".npz"), **d)
        print(p, len(z["raw"]), len(real["raw"]), flush=True)
    save(
        "summary.json",
        dict(
            index=index,
            heads=HEADS,
            targets=TARGETS,
            synthetic=5760,
            split="Other five products only. Also exclude template parity of the target on synthetic.",
            model="Closed form ridge 0.1. All weights saved. No optimization or pseudorandom draws.",
        ),
    )


if __name__ == "__main__":
    main()
