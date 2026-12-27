"""Y09. Move camera and memory simultaneously, freezing local pixels and RGB deltas."""

import argparse
import json

import numpy as np
from PIL import Image
import torch

from common import OUT, expired, save, sha, parent_file, read_jsonl
from contrast.standalone import VisualOnly
from roles.data import load_rgb
from scale.factor import Radii
from scorecard import parents
from susceptibility.design import ALL, center, edit, population, split
from susceptibility.observe import measure

CASES = ("joint_plus", "joint_minus", "orthogonal")


def translate(im, direction):
    if not direction:
        return im
    y = 11 - 11 * direction
    x = 11 + 11 * direction
    padded = np.pad(np.asarray(im), ((11, 11), (11, 11), (0, 0)), mode="reflect")
    return Image.fromarray(padded[y : y + 1024, x : x + 1024])


def moved(site, direction):
    y, x = center(site, "seen")
    return y + 11 * direction, x - 11 * direction


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("3B", "7B"))
    a = parser.parse_args()
    model = a.model
    original, source = parents()[:2]
    prior = read_jsonl(parent_file(original, "items.jsonl"))
    keys = {(r["id"], r["site"]): r for r in prior if r["group"] == "seen" and r["split"] == "same"}
    assert len(keys) == 16 * 8
    e = VisualOnly(source, model)
    cfg = dict(
        products=ALL[:4],
        model=model,
        cases=CASES,
        sides=[392, 672],
        source=original,
        axes=["group", "case", "base/defect/control", "merged_cell"],
    )
    save("design.json", cfg)
    out = [[], []]
    with (OUT / "records.jsonl").open("x") as stream:
        for p in ALL[:4]:
            refs, _, bases = population(p)
            normal = [load_rgb(r) for r in refs]
            banks = {}
            for direction in (1, -1, 0):
                expired()
                for side in (392, 672):
                    v = [measure(e, translate(im, direction), side, side) for im in normal]
                    banks[direction, side] = Radii(torch.stack(v), side)

            def encode(im, direction):
                shifted = translate(im, direction)
                return [
                    banks[direction, side](measure(e, shifted, side, side))[1].cpu().numpy()
                    for side in (392, 672)
                ]

            for i, row in enumerate(bases):
                if split(p, i) != "same":
                    continue
                im = load_rgb(row)
                originals = {k: encode(im, k) for k in (1, -1, 0)}
                for j in range(8):
                    expired()
                    a1, q = edit(im, i, j, "seen")
                    a2, t = edit(im, i, j, "seen", turn=True)
                    assert q["hashes"] == keys[row["id"], j]["hashes"]
                    assert abs(t["angle"] - q["angle"] - np.pi / 2) < 1e-10
                    samples = [[], []]
                    for direction in (1, -1, 0):
                        images = a1 if direction else a2
                        scores = [originals[direction]] + [encode(v, direction) for v in images]
                        for bucket, z in zip(samples, zip(*scores, strict=True), strict=True):
                            bucket.append(np.stack(z))
                    values = [np.stack(x) for x in samples]
                    for bucket, z in zip(out, values, strict=True):
                        assert np.isfinite(z).all()
                        bucket.append(z)
                    record = dict(
                        id=row["id"],
                        site=j,
                        base_i=i,
                        product=p,
                        original=q,
                        rotated=t,
                        centers=[moved(j, d) for d in (1, -1, 0)],
                        hashes=[sha(x.tobytes()) for x in values],
                    )
                    print(json.dumps(record), file=stream, flush=True)
                print(p, i, len(out[0]), flush=True)
            del banks
    for side, maps in zip(cfg["sides"], out, strict=True):
        assert len(maps) == 128
        np.save(OUT / f"maps{side}.npy", np.stack(maps))
    save(
        "summary.json",
        dict(
            items=128,
            model=model,
            conditions=3,
            objects=16,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )


if __name__ == "__main__":
    main()
