"""HAAR1. Raw photometry on a fixed 56-square grid, no query labels or maps."""

from functools import lru_cache
import numpy as np
from PIL import Image
from common import OUT, PRODUCTS, EXPAND, expired, save
from evidence.verify import groups
from roles.data import load_rgb

P = PRODUCTS + EXPAND
N = 56


def levels(im):
    a, b = im[::2, ::2], im[::2, 1::2]
    c, d = im[1::2, ::2], im[1::2, 1::2]
    mu = (a + b + c + d) * 0.25
    return mu, [np.abs(x) * 0.5 for x in ((a - b) + (c - d), (a + b) - (c + d), (a - b) - (c - d))]


@lru_cache(None)
def reduction(s):
    group = (2 * np.arange(s) + 1) * N // (2 * s)
    n = np.bincount(group)
    assert n.min() > 0 and n.sum() == s
    return np.cumsum(n) - n, np.outer(n, n)


def pool(a, kind="mean"):
    s = a.shape[0]
    assert a.shape == (s, s)
    ix, den = reduction(s)
    op = {"mean": np.add, "min": np.minimum, "max": np.maximum}[kind]
    x = op.reduceat(op.reduceat(a, ix, axis=0), ix, axis=1)
    if kind == "mean":
        x = x / den
    return x.reshape(-1)


def features(im):
    assert im.size == (1024, 1024)
    g = np.asarray(im.convert("L"), dtype=np.float32)
    mid, high = levels(g)
    base, low = levels(mid)
    h = np.column_stack([np.log1p(pool(t)) for t in high])
    l = np.column_stack([np.log1p(pool(t)) for t in low])
    dynamic = pool(g, "max") - pool(g, "min")
    return np.column_stack([h, l, pool(g) / 255.0, np.log1p(dynamic)])


def scores(a):
    def z(x):
        ref = x[:8]
        return (x[8:] - ref.mean(0)) / np.maximum(ref.std(0), 0.1)

    high, low = a[:, :, :3], a[:, :, 3:6]
    r = high - low
    return dict(
        relative=z(r).max(-1),
        negative=(-z(r)).max(-1),
        high=z(high).max(-1),
        raw=high[8:].max(-1),
        low=z(low).max(-1),
        light=np.abs(z(a[:, :, 6])),
        span=z(a[:, :, 7]),
        ref=np.broadcast_to(high[:8].mean(0).max(-1), high[8:, :, 0].shape),
    )


def logic_tests():
    for s in (256, 512, 1024):
        ix, n = reduction(s)
        assert len(ix) == N
        np.testing.assert_array_equal(pool(np.ones((s, s))), 1)
    for k in range(3):
        a = np.array([[[9, 1], [9, 1]], [[9, 9], [1, 1]], [[9, 1], [1, 9]]])[k]
        mu, v = levels(a)
        np.testing.assert_array_equal(mu, 5)
        np.testing.assert_array_equal(np.ravel(v), np.eye(3)[k] * 8)
    rng = np.random.default_rng(513)
    a = rng.integers(0, 256, (512, 512)).astype(np.float32)
    iy = (2 * np.arange(512) + 1) * N // 1024
    for i, j in ((0, 0), (1, 12), (17, 21), (55, 55)):
        region = a[iy == i][:, iy == j].astype(float)
        for k in ("mean", "max", "min"):
            assert pool(a, k)[i * N + j] == getattr(region, k)()


def main():
    logic_tests()
    count = 0
    for p in P:
        rows, h, g, ref = groups(p)
        native = []
        up = []
        for row in ref + rows + h:
            expired()
            im = load_rgb(row)
            native.append(features(im))
            low = im.resize((280, 280), Image.Resampling.BICUBIC)
            up.append(features(low.resize((1024, 1024), Image.Resampling.BICUBIC)))
        count += len(rows + h)
        output = scores(np.stack(native))
        proxy = scores(np.stack(up))
        for k in ("relative", "high", "span"):
            output["up_" + k] = proxy[k]
        assert all(x.shape == (len(rows + h), N * N) and np.isfinite(x).all() for x in output.values())
        np.savez(OUT / (p + ".npz"), **{k: x.astype(np.float32) for k, x in output.items()})
        save(p + ".json", dict(ids=[r["id"] for r in rows + h], refs=[r["id"] for r in ref]))
        print(p, len(rows + h), flush=True)
    assert count == 774
    save(
        "summary.json",
        dict(
            count=count,
            products=P,
            grid=N,
            keys=list(output),
            floor=0.1,
            features="PIL L, log1p mean abs Haar at 2x2 and 4x4. Signed difference, standardize by eight references per position/channel. Coordinate via block centers.",
            low="PIL BICUBIC RGB 1024 to 280 to 1024.",
        ),
    )


if __name__ == "__main__":
    main()
