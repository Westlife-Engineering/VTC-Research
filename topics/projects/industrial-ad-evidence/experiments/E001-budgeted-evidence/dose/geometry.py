"""DOSE3. Test geometric hypotheses on 3B only. Every view shares exactly one path."""

import json
import sys
import numpy as np
import torch
from PIL import Image
from common import OUT, save, expired, parent_file
from contrast.standalone import VisualOnly
from dose.edit import DOSES, SITES, translate, build
from dose.measure import qwen
from roles.data import load_rgb
from scale.factor import Radii
from scorecard import read, parents
from susceptibility.design import population
from susceptibility.observe import measure

REGIONS = SITES + ((416, 608), (608, 416))
SIDES = (392, 672)
AMOUNTS = dict(pre=(7, 7), post=(3, 5), equal=(7, 12), patch=(14, 14), cell=(28, 28))
PATHS = {
    "raw": (0, 0),
    **{
        name + suffix: tuple(sign * x for x in z)
        for name, z in AMOUNTS.items()
        for sign, suffix in ((1, "P"), (-1, "M"))
    },
}


def shift(image, step):
    other = translate(image, (step, -step))
    if step:
        s = image.width
        index = lambda d: slice(max(0, d), min(s, s + d))
        assert np.array_equal(
            np.asarray(image)[index(step), index(-step)], np.asarray(other)[index(-step), index(step)]
        )
    return other


def view(image, name, side):
    v = PATHS[name][SIDES.index(side)]
    native = name.startswith("pre")
    if native:
        image = shift(image, v)
    image = image.resize((side, side), Image.Resampling.BICUBIC)
    return image if native else shift(image, v)


def edits(im, i):
    for site, center in enumerate(REGIONS):
        for rec, triplet in build(im, i, site % 2, center):
            rec["site"] = site
            yield rec, triplet[1:]


def restore(job, side, j):
    raw = np.load(parent_file(job, f"maps.{side}.{j}.npy"))
    x = raw.reshape(8, 37, -1, 4)
    y = x[:, 1:].reshape(8, 12, 3, -1, 4)[:, :, 1:].reshape(8, 24, -1, 4)
    return np.concatenate([x[:, :1], y], axis=1)


@torch.inference_mode()
def main():
    name = sys.argv[1]
    p = "bottle_cap"
    source, asset, pilot, repeat = parents()[:4]
    refs, stats, bases = population(p)
    meta = dict(
        product=p,
        kind="3B",
        name=name,
        steps=PATHS[name],
        sides=SIDES,
        source=source,
        asset=asset,
        refs=[r["id"] for r in refs],
        stats=[r["id"] for r in stats],
        base=[r["id"] for r in bases],
        doses=DOSES,
        sites=REGIONS,
        shapes=["arc", "compact"],
    )
    check = name in ("raw", "preP")
    for k, job in enumerate([pilot, repeat]):
        cfg = read(job)
        for field in ("source", "asset", "kind", "product", "stats", "refs", "doses"):
            assert meta[field] == cfg[field] or list(meta[field]) == cfg[field]
        assert meta["base"][k * 8 : k * 8 + 8] == cfg["base"]
    save("design.json", meta)
    net = VisualOnly(asset, "3B")

    def embed(im, side):
        return measure(net, view(im, name, side), side, side)

    banks = [Radii(torch.stack([embed(load_rgb(r), side) for r in refs]), side) for side in SIDES]

    def score(im):
        expired()
        return [qwen(bank, embed(im, side)).cpu().numpy() for bank, side in zip(banks, SIDES)]

    j = int(name == "preP")
    normal = list(zip(*[score(load_rgb(row)) for row in stats]))
    old = []
    for side, z in zip(SIDES, normal):
        fit = np.stack(z)
        assert np.isfinite(fit).all()
        np.save(OUT / f"fit.{side}.npy", fit)
        if check:
            for job in (pilot, repeat):
                np.testing.assert_array_equal(fit, np.load(parent_file(job, f"fit.{side}.{j}.npy")))
            old.append(np.concatenate([restore(job, side, j) for job in (pilot, repeat)]))
    store = [[] for side in SIDES]
    with (OUT / "edits.jsonl").open("x") as f:
        for i, r in enumerate(bases):
            im = load_rgb(r)
            values = [score(im)]
            for rec, pair in edits(im, i):
                print(json.dumps(rec), file=f)
                values.extend(score(image) for image in pair)
            assert len(values) == 49
            for k, z in enumerate(zip(*values)):
                x = np.stack(z)
                assert np.isfinite(x).all()
                if check:
                    np.testing.assert_array_equal(x[:25], old[k][i])
                store[k].append(x)
            print(name, i, flush=True)
    for data, side in zip(store, SIDES):
        np.save(OUT / f"maps.{side}.npy", np.stack(data))
    save(
        "summary.json",
        dict(
            **meta,
            checked_prior=check,
            n_queries=2 * 49 * len(bases),
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )


if __name__ == "__main__":
    main()
