"""D9: rebuild both scales with eight independent normal references and 16 trainfit."""

import argparse

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from common import OUT, PRODUCTS, EXPAND, product_rows, expired, save
from engine import Engine
from roles.data import load_rgb
from synth.proposal import embed, features, population
from vision.grid import neighbors
from vision.prefix import start, advance, merger, normalized, visual_map, top2


def encode(e, row, side):
    rgb = load_rgb(row)
    st = start(e, rgb, side)
    v16 = advance(e, st, 16).raster()
    v20 = advance(e, st, 20).raster()
    final = merger(e, advance(e, st, 32))
    return rgb.resize((side, side), Image.Resampling.BICUBIC), dict(blocks={16: v16}, visual=final), v20


def pools(product):
    initial = product_rows(product, "manifest" if product in PRODUCTS else "extension")
    extra = product_rows(product, "extra", roles=("extra",))["extra"]
    stat = product_rows(product, "trainfit", roles=("trainfit",))["trainfit"]
    hidden = product_rows(product, "visibility", roles=("hidden",))["hidden"]
    seq = extra + stat + initial["ref"] + initial["fit"] + initial["dev"] + hidden
    assert len(extra) == 8 and len(stat) == 16
    assert all(r.get("cohort") != "transfer" for r in seq)
    for k in ("id", "group", "file_sha256"):
        assert len({r[k] for r in seq}) == len(seq)
    teachers = population()
    overlap = {}
    for name, group in {**initial, "extra": extra, "trainfit": stat, "hidden": hidden}.items():
        overlap[name] = {}
        for part in ("train", "val", "test"):
            by = {
                key: len({r[key] for r in teachers if r["part"] == part} & {r[key] for r in group})
                for key in ("id", "group", "file_sha256")
            }
            assert len(set(by.values())) == 1
            overlap[name][part] = by["id"]
            if name != "fit" or product not in PRODUCTS:
                assert by["id"] == 0
    return extra, stat + initial["dev"] + hidden, overlap


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("products", choices=PRODUCTS + EXPAND, nargs="+")
    args = parser.parse_args()
    e = Engine()
    stats = {}
    for p in args.products:
        ref, seq, audit = pools(p)
        save(
            f"{p}-selection.json",
            dict(ref=[r["id"] for r in ref], ids=[r["id"] for r in seq], teacher_overlap=audit),
        )
        for side in (392, 672):
            far = neighbors(side, e.device)
            source = [encode(e, r, side) for r in ref]
            bank = [F.normalize(torch.stack(v), dim=-1) for v in zip(*[embed(x) for _, x, _ in source])]
            b20 = [normalized(v) for _, _, v in source]
            feats, base = [], []
            for i, row in enumerate(seq):
                expired()
                image, x, y = encode(e, row, side)
                feats.append(features(image, x, bank))
                base.append(top2(visual_map(y, b20, far)))
                if i % 50 == 0:
                    print(p, side, i + 1, len(seq), flush=True)
            assert np.isfinite(feats).all() and np.isfinite(base).all()
            np.save(OUT / f"{p}-{side}.npy", np.stack(feats))
            save(f"{p}-{side}.json", dict(b20=base))
            stats[p] = dict(n=len(seq), reference=len(ref), overlap=audit)
    save("summary.json", stats)


if __name__ == "__main__":
    main()
