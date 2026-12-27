"""DINO26b4a. Low-dimensional local substitutes, same order and selected training sites."""

import numpy as np
from common import OUT, expired, save
from scorecard import parents, table
from centroidstudy.base import P, reload_data, ridge, convert, MODELS, train, matrix, quantize
from subpatch.features import PENALTY

TAGS = (
    "MA",
    "MG",
    "WA",
    "WG",
    "MWAG",
    "MAG",
    "WAG",
    "M",
    "A",
    "TMAG",
    "DMAG",
    "TDMWGA",
    "isoMA",
    "isoMG",
    "isoWA",
    "isoWG",
    "plainMA",
    "plainMG",
)


def local(x, key):
    h = x["H"]
    r = x["R"]
    d = dict(T=h[:, :9], D=h[:, 9:18], M=h[:, 18:20], W=h[:, 20:], G=r[:, :2], A=r[:, 2:])
    return np.hstack([d[j] for j in key])


def isotropic(x, y):
    # Two scalar coefficients, no bias or mixing between x and y axes.
    x2 = x.reshape(len(x), 2, 2).transpose(0, 2, 1).reshape(-1, 2)
    target = y.reshape(-1)
    scale = np.maximum(np.sqrt((x2**2).mean(0)), 1.0e-10)
    u = x2 / scale
    beta = np.linalg.solve(u.T @ u + len(u) * PENALTY * np.eye(2), u.T @ target) / scale
    return np.vstack([np.eye(2) * t for t in beta]), np.zeros(2)


def solve(d, p, tag, fold):
    key = tag.removeprefix("iso").removeprefix("plain")
    xs = []
    ys = []
    for q in P:
        if q == p:
            continue
        z = d[q]["z"]
        idx = z["near"].copy()
        if fold is not None:
            idx &= z["base"] % 2 != fold
        xs.append(local(d[q]["x"], key)[idx])
        ys.append(z["tag"][idx])
    x, y = np.concatenate(xs), np.concatenate(ys)
    if tag.startswith("iso"):
        b, c = isotropic(x, y)
    elif tag.startswith("plain"):
        b, c = 0.5 * np.vstack([np.eye(2), np.eye(2)]), np.zeros(2)
    else:
        b, c = ridge(x, y)
    test = d[p]["test"] if fold is None else d[p]["x"]
    return local(test, key) @ b + c, b, c


def main():
    job = parents()[0]
    d = reload_data(job)
    rows = []
    for p in P:
        expired()
        scores = {}
        models = {}
        for key in TAGS:
            v, b, c = solve(d, p, key, None)
            models[key + ".weight"] = b
            models[key + ".bias"] = c
            scores[key + ".ix"] = convert(d[p]["sites"], v)
            scores[key + ".value"] = v
            if key == "TDMWGA":
                bb, cc, _ = train(d, p, "HR")
                np.testing.assert_array_equal(bb, b)
                np.testing.assert_array_equal(cc, c)
            rows.append(
                dict(
                    product=p,
                    tag=key,
                    width=len(b),
                    intercept_norm=np.linalg.norm(c),
                    first=b[0, 0],
                    second=b[2, 0] if len(b) > 2 else None,
                )
            )
        np.savez_compressed(OUT / (p + ".pred.npz"), **scores)
        np.savez_compressed(OUT / (p + ".models.npz"), **models)
    table("coefficients.csv", rows)
    save("summary.json", dict(fit=job, arms=TAGS, verified=True, penalty=PENALTY))


if __name__ == "__main__":
    main()
