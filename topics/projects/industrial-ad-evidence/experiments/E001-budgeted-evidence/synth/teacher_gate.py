"""D16. Native-image matched gain labels for paying a second visual encode."""

import argparse
import json

import numpy as np
from PIL import Image
import torch

from common import OUT, PRODUCTS, expired, parent_file, read_jsonl, save
from engine import Engine, tensor_hash
from kernels import packed
from roles.data import load_rgb
from synth.blocked import BlockBank
from synth.edits import base_image, digest
from synth.independent import pools
from synth.proposal import edit_at, population
from synth.runtime import advance
from vision import prefix
from vision.grid import neighbors


def native(image, variants):
    """Lift the signed RGB difference only. Keep the original unedited pixels."""
    pixels = np.asarray(image).astype(np.float32)
    baseline = np.asarray(variants[0]).astype(np.float32)
    out = [image]
    for v in variants[1:]:
        residual = np.asarray(v).astype(np.float32) - baseline
        lifted = np.stack(
            [
                np.asarray(Image.fromarray(c).resize(image.size, Image.Resampling.BICUBIC))
                for c in residual.transpose(2, 0, 1)
            ],
            axis=-1,
        )
        edited = (pixels + lifted).round().clip(0, 255).astype(np.uint8)
        out.append(Image.fromarray(edited))
    return out


def history(prior):
    keys = {}
    for run in json.loads(parent_file(prior, "config.json").read_text())["parent_run_ids"]:
        for r in read_jsonl(parent_file(run, "teacher.jsonl")):
            key = r["id"], r["edit"]["t"]
            assert key not in keys
            keys[key] = r["edit"]["rgb"]
    assert len(keys) == 384
    return keys


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("product", choices=PRODUCTS)
    p = parser.parse_args().product
    check, teacher = json.loads((OUT / "config.json").read_text())["parent_run_ids"][:2]
    valid = history(teacher)
    pop = [r for r in population() if r["product"] == p]
    assert len(pop) == 16
    ref, _, audit = pools(p)
    e = Engine()
    far = neighbors(392, e.device)

    def encode(im, side):
        return advance(e, packed.start(e, im, side), 20).raster()

    banks = {}
    for side in (392, 672):
        packed_refs = torch.stack([prefix.normalized(encode(load_rgb(r), side)) for r in ref])
        prior = json.loads(parent_file(check, f"{p}-{side}.json").read_text())
        assert tensor_hash(packed_refs) == prior["ref_sha"]
        banks[side] = packed_refs if side == 392 else BlockBank(packed_refs, 4)

    def heat(im):
        low = prefix.visual_map(encode(im, 392), banks[392], far)
        high = banks[672](encode(im, 672))
        return torch.cat((low, high)).cpu().numpy()

    cases = []
    with (OUT / "edited.jsonl").open("x") as meta:
        for row in pop:
            expired()
            im = load_rgb(row)
            clean = heat(im)
            base = base_image(im)
            for t in range(12):
                sims, edit = edit_at(row, base, t)
                assert edit["rgb"] == valid[row["id"], t]
                triplet = native(im, sims)
                cases.append(np.stack([clean] + [heat(v) for v in triplet[1:]]))
                delta = [np.asarray(v, dtype=float) - np.asarray(im) for v in triplet[1:]]
                energy = [float(np.linalg.norm(z.ravel(), ord=edit["norm"])) for z in delta]
                count = [int((v != 0).any(2).sum()) for v in delta]
                assert min(energy) > 0
                obj = dict(
                    id=row["id"],
                    product=p,
                    part=row["part"],
                    t=t,
                    family=edit["family"],
                    raw_hash=[digest(v.tobytes()) for v in triplet],
                    norm=edit["norm"],
                    edited=edit["rgb"],
                    energy=energy,
                    changed=count,
                )
                print(json.dumps(obj), file=meta, flush=True)
            print(row["part"], len(cases), flush=True)
    x = np.stack(cases)
    assert x.shape == (192, 3, 196 + 576) and np.isfinite(x).all()
    np.save(OUT / "maps.npy", x)
    save(
        "summary.json",
        dict(
            product=p,
            ids=[r["id"] for r in pop],
            audit=audit,
            shape=x.shape,
            layout=["C1 native", "lifted scratch or ring", "lifted light"],
            layer=20,
            side=[392, 672],
            retrieval=["per reference", "tile4"],
        ),
    )


if __name__ == "__main__":
    main()
