"""Build paired labels from synthetic interventions. All operational features come from the low run."""
import numpy as np
from common import parent_file
from scorecard import read
from centroidstudy.base import load, matrix
from subpatch.features import quantize
from subpatch.online import neighborhoods
from semanticpair.review_local import joined
from mapfusion.subpixel import move
from depthbudget.design import shapes
from actionvalue.replay import distance


def corpus(job, plan):
    info = read(job)
    p = info["product"]
    d = load(info["original"])
    ids = d["cfg"]["ids"]
    with np.load(parent_file(plan, p + ".npz")) as f:
        count = len(f["ids"])
        assert ids[16:16+count] == f["ids"].tolist()
        early = f["early"]
    cfg = read(plan)
    with np.load(parent_file(cfg["fixed"], p + ".npz")) as f:
        t = f["mean.score"][:16].max() + 1.5
    with np.load(parent_file(cfg["coords"], p + ".npz")) as f:
        mix = f["280b12.mix"]
        old = f["280b12.old"]
    with np.load(parent_file(info["original"], "real.npz")) as f:
        raw = f["field"][16:16+count]
    norm = lambda x: (x.astype(float) - d["cfg"]["mu"]) / d["cfg"]["sd"]
    real = norm(raw)
    assert np.array_equal((np.take_along_axis(real, d["sites"][16:16+count], axis=1).mean(1) > t), early)
    result = dict(id=np.array(ids[16:16+count])[early], v=signals(real[early], old[early], mix[early], t),
                  mix=mix[early], old=old[early])
    with np.load(parent_file(info["original"], "edited.npz")) as f:
        h = norm(f["field"])
    with np.load(parent_file(info["original"], "truth.npz")) as f:
        pixels = [f0 for f0 in np.split(f["raster"], f["index"][1:-1])]
    idx = np.flatnonzero(np.take_along_axis(h, d["ix"], axis=1).mean(1) > t)
    a = d["ix"][idx]
    sites = np.column_stack([a, neighborhoods(20)[a[:, 0]]])
    with np.load(parent_file(job, "extra.npz")) as src, np.load(parent_file(info["dense"], p + ".npz")) as s:
        low = joined(src["local"][idx].reshape(-1, 384), h[idx][
            np.arange(len(idx))[:, None, None], neighborhoods(20)[sites]])
        high = []
        for k in ("11", "12"):
            fit = s["784.far32." + k + ".raw"][:16]
            z = (src[k + "_heat"][idx].astype(float) - fit.mean()) / fit.std()
            high.append((src[k + "_sites"][idx], joined(src[k + "_values"][idx].reshape(-1, 384), z)))
    np.testing.assert_array_equal(low.reshape(len(idx), 11, -1)[:, :2], matrix(d["x"], "VH").reshape(960, 2, -1)[idx])
    d["synthetic"] = dict(idx=idx, sites=sites, hidden=low, high=high, z=h[idx], t=t,
                          masks=[pixels[i] for i in idx])
    d["real"] = result
    return d


def points(ix, n):
    return (np.stack(np.divmod(ix, n), axis=-1) + .5) / n


def signals(z, old, mix, t):
    """Geometric and local contrasts, measured at the initial pair and the chosen neighbor."""
    sites = np.column_stack([old, mix[:, 1]])
    patch = (sites // 300 // 15) * 20 + sites % 300 // 15
    v = z[np.arange(len(z))[:, None, None], neighborhoods(20)[patch]]
    a, b, c = v[:, :, 4].T
    gap = a - b
    sep = distance(patch[:, :2], 20)
    display = distance(mix, 300)
    base = np.column_stack([(a + b)/2 - t, gap, sep > 100, display, display > 36.1081333470564,
                            np.log1p(sep), np.minimum(display, 60)])
    delta = 20 * (points(sites, 300) - points(patch, 20))
    center = np.linalg.norm(delta, axis=2)
    clip = np.max(abs(delta), axis=2)
    ht = np.sort(v, axis=2)
    contrast = v[:, :, 4] - ht[:, :, 4]
    peak = v[:, :, 4] - ht[:, :, -2]
    axis = delta[:, 0] - delta[:, 2]
    align = np.sum(delta[:, 0] * delta[:, 2], axis=1)
    return np.column_stack([base, a - c, b - c, a, b, c, center, clip, clip >= 7/15 - 1.e-8,
                            np.linalg.norm(axis, axis=1), align, contrast, peak, v.std(axis=2),
                            np.exp(ht - ht[:, :, -1:]).sum(2), old[:, 1] == mix[:, 1]])


def mixed(sites, z, delta):
    pos = move(sites, 20, delta)
    v = np.stack(np.divmod(sites[:, 2:], 20), -1) - np.stack(np.divmod(sites[:, :1], 20), -1)
    norm = np.linalg.norm(v, axis=-1)
    ok = norm > 0
    ray = ((v / np.maximum(norm[:, :, None], 1.e-12)) @ delta[:, 0, :, None])[:, :, 0]
    ray[~ok] = -np.inf
    heat = np.take_along_axis(z, sites[:, 2:], axis=1)
    heat[~ok] = -np.inf
    direct = (distance(sites[:, :2], 20) > 100) & np.any(delta[:, 0] != 0, axis=1)
    j = np.where(direct, ray.argmax(1), heat.argmax(1)) + 2
    return pos[:, :2], np.column_stack([pos[:, 0], pos[np.arange(len(j)), j]])


def labels(d, w, bias, sub, engine):
    assert sub.dtype == bool and sub.shape == d["synthetic"]["idx"].shape
    u = d["synthetic"]
    sites, z, idx = [u[k][sub] for k in ("sites", "z", "idx")]
    def predict(features, count):
        return quantize(features.reshape(len(u["idx"]), count, -1)[sub] @ w + bias)
    old, mix = mixed(sites, z, predict(u["hidden"], 11))
    high = [move(pair[sub], 56, predict(feat, 2)) for pair, feat in u["high"]]
    coverage = []
    for i, pix in enumerate([u["masks"][s] for s in np.flatnonzero(sub)]):
        row = []
        for pair, n in zip((mix[i], high[0][i], high[1][i]), (300, 840, 840), strict=True):
            chosen = engine(pair, n, shapes(pair, n))
            row.append(np.isin(chosen, pix, assume_unique=True).sum() / len(pix))
        coverage.append(row)
    return idx, signals(z, old, mix, u["t"]), np.array(coverage)
