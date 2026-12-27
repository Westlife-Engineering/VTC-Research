"""DOSE5. Six dev products. Real-IAD predictions without labels or masks at inference."""

import sys
import numpy as np
import torch
from common import OUT, expired, save, sha, read_jsonl, parent_file
from contrast.score import P
from contrast.standalone import VisualOnly
from dose.measure import qwen
from dose.window_layers import extract
from evidence.verify import groups
from kernels import packed
from roles.data import load_rgb
from scale.factor import Radii
from scorecard import read, parents

SIDES = dict(repeat=672, order=672, bothP=672, bothM=672, large=896, larger=1008)


def observe(net, im, key):
    if key in ("order", "bothP", "bothM"):
        return extract(net, im, key)
    side = SIDES[key]
    st = packed.start(net, im, side)
    return packed.advance(net, st, 20).raster()


def canonical(source, p, rows, ref):
    job = read(source)["index"][p]["3B"]["672"]
    cfg = read(job, "design.json")
    assert cfg["refs"] == [r["id"] for r in ref] and cfg["taps"][1] == 20
    prior = read_jsonl(parent_file(job, "predictions.jsonl"))
    assert [r["id"] for r in rows] == [r["id"] for r in prior]
    maps = np.load(parent_file(job, "maps.npy"))
    assert all(r["sha"] == sha(x.tobytes()) for r, x in zip(prior, maps, strict=True))
    return maps[:, 1, 1, 1, 1].copy()


@torch.inference_mode()
def main():
    key = sys.argv[1]
    side = SIDES[key]
    source, asset = parents()[:2]
    net = VisualOnly(asset, "3B")
    index = {}
    count = 0
    checks = 0
    for p in P:
        expired()
        rows, h, g, ref = groups(p)
        items = rows + h
        bank = Radii(torch.stack([observe(net, load_rgb(r), key) for r in ref]), side)
        raw = []
        for r in items:
            expired()
            x = qwen(bank, observe(net, load_rgb(r), key)).amax(-1).cpu().numpy()
            assert x.shape == ((side // 28) ** 2,) and np.isfinite(x).all()
            raw.append(x)
        del bank
        y = np.stack(raw)
        if key == "repeat":
            orig = canonical(source, p, items, ref)
            np.testing.assert_array_equal(y, orig)
            checks += len(items)
        np.save(OUT / f"{p}.npy", y)
        index[p] = dict(
            ref=[r["id"] for r in ref], ids=[r["id"] for r in items], hashes=[sha(x.tobytes()) for x in y]
        )
        count += len(items)
        print(key, p, count, flush=True)
    assert count == 774
    save("design.json", index)
    save(
        "summary.json",
        dict(
            source=source,
            asset=asset,
            arm=key,
            side=side,
            checked=checks,
            n=count,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )


if __name__ == "__main__":
    main()
