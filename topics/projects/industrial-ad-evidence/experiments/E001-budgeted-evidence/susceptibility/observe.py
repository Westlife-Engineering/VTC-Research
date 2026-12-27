"""Y01/02. Collect true b20 maps under three observation kernels for each edited RGB."""

import argparse
from time import perf_counter
import json

import numpy as np
import torch
from common import OUT, save, expired, parent_file, sha
from contrast.standalone import VisualOnly
from kernels import packed
from roles.data import load_rgb
from scale.factor import Radii, raster
from scorecard import parents, read
from susceptibility.design import population, split, sites, edit, ALL, PATHS


def measure(e, im, source, side):
    st = packed.start(e, raster(im, source, side), side)
    return packed.advance(e, st, 20, tile=0 if side == 392 else None).raster()


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=("3B", "7B"))
    ap.add_argument("product", choices=ALL)
    ap.add_argument("--start", default=0, type=int)
    ap.add_argument("--stop", default=16, type=int)
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    p = a.product
    s01, source = parents()[:2]
    index = read(s01)["index"][p][a.model]
    refs, stats, base = population(p)
    selected = range(a.start, a.stop) if not a.pilot else [0]
    save(
        "design.json",
        dict(
            model=a.model,
            product=p,
            paths=PATHS,
            refs=[r["id"] for r in refs],
            stats=[r["id"] for r in stats],
            base=[r["id"] for r in base],
            selected=list(selected),
            pilot=a.pilot,
            s01=s01,
            index=index,
            axes=["triplet", "variant", "radius", "merged_cell"],
        ),
    )
    e = VisualOnly(source, a.model)
    reference = [load_rgb(r) for r in refs]
    banks = []
    for j, (src, side) in enumerate(PATHS):
        expired()
        bank = Radii(torch.stack([measure(e, im, src, side) for im in reference]), side)
        banks.append(bank)
        run = index[str(side)]
        q = read(run, "design.json")
        assert q["refs"] == [r["id"] for r in refs] and q["taps"][1] == 20
        original = np.load(parent_file(run, "maps.npy"), mmap_mode="r")[:16]
        with parent_file(run, "predictions.jsonl").open() as stream:
            for row, v in zip(stats, original, strict=True):
                rec = json.loads(next(stream))
                assert rec["id"] == row["id"] and rec["sha"] == sha(v.tobytes())
        i = int(src == 672)
        pred = bank(measure(e, load_rgb(stats[0]), src, side)).cpu().numpy()
        assert np.array_equal(pred, original[0, i, i, 1])
        np.save(OUT / f"stats{j}.npy", original[:, i, i, 1])

    def score(im):
        return [
            bank(measure(e, im, *setting)).cpu().numpy() for bank, setting in zip(banks, PATHS, strict=True)
        ]

    out = [[] for _ in PATHS]
    n = 0
    start = perf_counter()
    with (OUT / "records.jsonl").open("x") as f:
        for i in selected:
            row = base[i]
            im = load_rgb(row)
            baseline = score(im)
            for group, site in sites(p, i):
                expired()
                if a.pilot and site >= 3:
                    continue
                changed, meta = edit(im, i, site, group)
                z = [baseline] + [score(v) for v in changed]
                blocks = [np.stack(t) for t in zip(*z, strict=True)]
                for bucket, arr in zip(out, blocks, strict=True):
                    assert np.isfinite(arr).all()
                    bucket.append(arr)
                meta.update(
                    id=row["id"], base_i=i, split=split(p, i), scores=[sha(v.tobytes()) for v in blocks]
                )
                print(json.dumps(meta), file=f, flush=True)
                n += 1
            print(p, i, split(p, i), n, round(perf_counter() - start, 3), flush=True)
    for j, items in enumerate(out):
        np.save(OUT / f"maps{j}.npy", np.stack(items))
    save(
        "summary.json",
        dict(
            product=p,
            model=a.model,
            n=n,
            objects=len(selected),
            seconds=perf_counter() - start,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            original_matches=3,
        ),
    )


if __name__ == "__main__":
    main()
