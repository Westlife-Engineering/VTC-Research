"""HAAR4a. All support and priorities are available from the 280 RGB and first map."""

import numpy as np
from PIL import Image
from common import OUT, expired, save, parent_file, sha
from evidence.verify import groups
from haar.audit import overlap, take
from haar.combine import picks
from haar.pixels import N, P
from peakspace.peaks import select
from phasegrid.score import split
from roles.data import load_rgb
from scorecard import read, parents
from smalltower.score import load, TAPS


def blocks(row):
    rgb = load_rgb(row).resize((280, 280), Image.Resampling.BICUBIC)
    im = (
        np.asarray(rgb.convert("L"), np.float32)
        .reshape(N, 5, N, 5)
        .transpose(0, 2, 1, 3)
        .reshape(N * N, 5, 5)
    )
    dx = np.diff(im, axis=2)
    dy = np.diff(im, axis=1)
    xy = np.diff(dx, axis=1) * 0.5
    edges = [np.log1p(np.abs(v).mean((1, 2))) for v in (dx, dy, xy)]
    span = np.log1p(np.ptp(im, axis=(1, 2)))
    mu = im.mean((1, 2)) / 255.0
    return np.column_stack([*edges, span, mu])


def signals(x):
    ref = x[:8].astype(float)
    y = x[8:].astype(float)
    mean = ref.mean(0)
    sd = ref.std(0)

    def z(mu, std):
        return (y - mu) / np.maximum(std, 0.1)

    def shift(v):
        return np.roll(v.reshape(N, N, 5), (17, 23), axis=(0, 1)).reshape(N * N, 5)

    def grad(v):
        return v[:, :, :3].max(2)

    total = z(mean, sd)
    return dict(
        gradient=grad(total),
        xy=total[:, :, 2],
        axis=total[:, :, :2].max(2),
        raw=grad(y),
        centered=grad(y - mean),
        shift=grad(z(shift(mean), shift(sd))),
        ref=np.broadcast_to(mean[:, :3].max(1), y.shape[:2]),
        light=np.abs(total[:, :, 4]),
        span=total[:, :, 3],
    )


def main():
    first, curves = parents()[:2]
    for p in P:
        rows, h, g, ref = groups(p)
        ids = [r["id"] for r in rows + h]
        job = read(curves)["index"][p]["280"]
        cfg = read(job, "design.json")
        assert cfg["ids"] == ids == read(first, p + ".json")["ids"] and cfg["refs"] == [r["id"] for r in ref]
        original = split(load(job, "half", 280)[:, TAPS.index(12), 2], 280)
        v = select(original, 20, "g2")
        r = overlap(20)
        shallow = (r @ original.reshape(-1, 20, 20) @ r.T).reshape(len(ids), -1)
        mask = np.zeros((len(ids), 100), bool)
        np.put_along_axis(mask, v.cells, True, axis=1)
        b = overlap(10) > 0
        outside = ~(b @ mask.reshape(-1, 10, 10) @ b.T).reshape(len(ids), -1)
        x = []
        for row in ref + rows + h:
            expired()
            x.append(blocks(row))
        maps = signals(np.stack(x))
        with np.load(parent_file(first, p + ".npz")) as f:
            maps["up_high"] = f["up_high"]
        tie = np.random.default_rng(int(sha(("HAAR2/" + p).encode())[:12], 16)).permutation(N * N)
        store = dict(g2=v.score, first=v.positions, shallow=shallow, allowed=outside)
        for k, a in maps.items():
            store["feature." + k] = a
        for tag, ok in (("all", np.ones_like(outside)), ("new", outside)):

            def order(x):
                return tie[np.argsort(-np.where(ok, x, -np.inf)[:, tie], axis=1, kind="stable")[:, :128]]

            region = order(shallow)
            store[tag + ".candidate"] = region
            store[tag + ".heat"] = region[:, :32]
            for name, a in maps.items():
                merged = take(region, picks(take(a, region), 32))
                store[tag + "." + name] = merged
                if name in ("gradient", "up_high", "span"):
                    store[tag + ".alone_" + name] = order(a)[:, :32]
                assert take(ok, merged).all()
        np.savez(OUT / (p + ".npz"), **store)
        save(p + ".json", dict(ids=ids, refs=cfg["refs"]))
        print(p, flush=True)
    save(
        "summary.json",
        dict(
            first=first,
            curves=curves,
            features=list(maps),
            products=P,
            channels=["dx", "dy", "dxy/2", "span", "mu/255"],
            floor=0.1,
        ),
    )


if __name__ == "__main__":
    main()
