"""DOSE1. Matched triplet and true baseline maps, independent fit calibration by condition."""

import json
import sys
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT, save, expired, parent_file
from contrast.standalone import VisualOnly
from dose.edit import DOSES, PHASES, SITES, SHAPES, translate, build
from roles.data import load_rgb
from scale.factor import Radii
from scorecard import read, parents
from smalltower.encoder import Small
from smalltower.grid import Memory
from smalltower.score import load, TAPS
from susceptibility.design import population
from susceptibility.observe import measure


def qwen(bank, x):
    g = bank.grid
    y = F.normalize(x.reshape(-1, 1280).float(), dim=-1)
    q = y.view(g * g, 4, 1280).index_select(0, bank.order).reshape(len(bank.keys), -1, 1280)
    sims = torch.bmm(q, bank.keys.transpose(1, 2))
    peaks = sims.view(len(q), bank.tile**2, 4, bank.m, -1).amax(-1)
    best = peaks.masked_fill(bank.far[1], -torch.inf).amax(-1)
    return (1 - best).reshape(-1, 4).index_select(0, bank.inverse)


def observation(kind, source, net, p, side, refs, stats, phase):
    images = [translate(load_rgb(r), phase) for r in refs]
    if kind == "dino":
        extract = lambda im: net.features(im, side, taps=(12,))[12]
        bank = Memory([extract(im) for im in images], side)
        score = lambda im: bank(extract(im))[2].cpu().numpy()
    else:
        extract = lambda im: measure(net, im, side, side)
        bank = Radii(torch.stack([extract(im) for im in images]), side)
        score = lambda im: qwen(bank, extract(im)).cpu().numpy()
    fit = np.stack([score(translate(load_rgb(r), phase)) for r in stats])
    if phase == (0, 0):
        index = read(source)["index"][p]
        if kind == "dino":
            job = index[str(side)]
            cfg = read(job, "design.json")
            expected = load(job, "half", side)[:16, TAPS.index(12), 2]
            assert cfg["ids"][:16] == [r["id"] for r in stats]
            np.testing.assert_array_equal(fit, expected)
        else:
            job = index[kind][str(side)]
            cfg = read(job, "design.json")
            z = np.load(parent_file(job, "maps.npy"), mmap_mode="r")[:16]
            i = int(side == 672)
            expected = z[:, i, i, 1, 1]
            np.testing.assert_array_equal(fit.max(-1), expected)
            assert cfg["taps"][1] == 20
            with parent_file(job, "predictions.jsonl").open() as f:
                assert [json.loads(next(f))["id"] for r in stats] == [r["id"] for r in stats]
        assert cfg["refs"] == [r["id"] for r in refs]
    return score, fit


@torch.inference_mode()
def main():
    kind, p = sys.argv[1:3]
    source, asset = parents()[:2]
    start, stop = map(int, sys.argv[3:5]) if len(sys.argv) > 3 else (0, 8)
    assert kind in ("dino", "3B", "7B") and 0 <= start < stop <= 16
    refs, stats, bases = population(p)
    sides = (280, 784) if kind == "dino" else (392, 672)
    meta = dict(
        kind=kind,
        product=p,
        source=source,
        asset=asset,
        refs=[r["id"] for r in refs],
        stats=[r["id"] for r in stats],
        base=[r["id"] for r in bases[start:stop]],
        indices=list(range(start, stop)),
        doses=DOSES,
        phases=PHASES,
        sites=SITES,
        shapes=SHAPES,
        sides=sides,
    )
    save("design.json", meta)
    net = Small(read(asset)["asset"]) if kind == "dino" else VisualOnly(asset, kind)
    count = 0
    with (OUT / "edits.jsonl").open("x") as log:
        for j, phase in enumerate(PHASES):
            expired()
            observers = [observation(kind, source, net, p, side, refs, stats, phase) for side in sides]
            for side, (_, fit) in zip(sides, observers):
                np.save(OUT / f"fit.{side}.{j}.npy", fit)
            store = [[] for _ in sides]
            for i in range(start, stop):
                im = load_rgb(bases[i])

                def record(image):
                    nonlocal count
                    expired()
                    moved = translate(image, phase)
                    for bucket, (score, _) in zip(store, observers):
                        v = score(moved)
                        assert np.isfinite(v).all()
                        bucket.append(v)
                        count += 1

                record(im)
                for site in range(len(SITES)):
                    for desc, variants in build(im, i, site):
                        if j == 0:
                            print(json.dumps(desc), file=log, flush=True)
                        for variant in variants:
                            record(variant)
                print(kind, p, j, i, count, flush=True)
            for side, data in zip(sides, store):
                raw = np.stack(data)
                assert len(raw) == (stop - start) * (1 + len(SITES) * len(DOSES) * len(SHAPES))
                np.save(OUT / f"maps.{side}.{j}.npy", raw)
    save(
        "summary.json",
        dict(**meta, observations=count, fit_checks=32, peak_mib=torch.cuda.max_memory_allocated() / 2**20),
    )


if __name__ == "__main__":
    main()
