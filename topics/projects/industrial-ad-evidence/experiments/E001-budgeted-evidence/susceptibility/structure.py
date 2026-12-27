"""Y02F. Unsigned, edit-blind descriptors of a potential site before any injection."""

import numpy as np
from PIL import Image

from common import OUT, save, sha, expired
from roles.data import load_rgb
from susceptibility.design import ALL, center, population, split


def layers(im):
    assert im.mode == "RGB" and im.size == (1024, 1024)
    l = im.resize((392, 392), Image.Resampling.BICUBIC)
    up = l.resize((672, 672), Image.Resampling.BICUBIC)
    h = im.resize((672, 672), Image.Resampling.BICUBIC)
    return [np.asarray(v).mean(-1) / 255 for v in (im, l, up, h)]


def geometry(point):
    v = np.asarray(point) / 1024
    out = [*v, *abs(v - 0.5), float(np.linalg.norm(v - 0.5))]
    for n in (14, 24, 28, 48):
        frac = np.remainder(v * n, 1)
        out.extend(np.minimum(frac, 1 - frac))
        out.append(np.minimum(frac, 1 - frac).min())
    return np.array(out)


def crop(a, pt, width):
    s = len(a)
    y, x = np.asarray(pt) * s // 1024
    half = max(4, int(round(width / 2 * s / 1024)))
    return a[y - half : y + half, x - half : x + half]


def field(g):
    y, x = np.gradient(g)
    cov = np.mean((y + x * 1j) ** 2)
    grad = np.hypot(x, y)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return [g.mean(), g.std(), grad.mean(), grad.std(), abs(cov) / (np.mean(grad**2) + 1.0e-6), lap.std()]


def features(data, pt):
    f = []
    for width in (48, 144):
        base, low, up, high = [crop(a, pt, width) for a in data]
        for image in (base, low, high):
            f.extend(field(image))
        diff = high - up
        f.extend([abs(diff).mean(), diff.std(), diff.std() / (high.std() + 0.001)])
    return np.asarray(f)


def main():
    records = {}
    bank = {}
    clean = {}
    where = {}
    for p in ALL:
        expired()
        refs, stats, bases = population(p)
        coords = np.array([[center(i, label) for i in range(8)] for label in ("seen", "shift", "new")])
        where[p] = np.array([[geometry(t) for t in row] for row in coords])

        def descriptors(r):
            data = layers(load_rgb(r))
            return np.array([[features(data, t) for t in row] for row in coords])

        bank[p] = np.stack([descriptors(r) for r in refs])
        clean[p] = np.stack([descriptors(r) for r in bases])
        records[p] = dict(
            refs=[r["id"] for r in refs],
            base=[r["id"] for r in bases],
            split=[split(p, i) for i in range(16)],
            points=coords.tolist(),
        )
        print(p, bank[p].shape, clean[p].shape, flush=True)
    arrays = dict(
        where=np.stack(list(where.values())),
        bank=np.stack(list(bank.values())),
        clean=np.stack(list(clean.values())),
    )
    assert all(np.isfinite(a).all() for a in arrays.values())
    np.savez(OUT / "inputs.npz", **arrays)
    save(
        "summary.json",
        dict(
            axes=["seen", "shift", "new"],
            products=ALL,
            index=records,
            shape={k: v.shape for k, v in arrays.items()},
            hashes={k: sha(v.tobytes()) for k, v in arrays.items()},
        ),
    )


if __name__ == "__main__":
    main()
