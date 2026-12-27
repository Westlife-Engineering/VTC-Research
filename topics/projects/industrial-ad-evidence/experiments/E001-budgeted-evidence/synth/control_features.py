"""D6v. Frozen 672 features for matched development controls only."""

import argparse

import numpy as np
import torch

from common import OUT, EXPAND, PRODUCTS, product_rows, save, expired
from roles.data import load_rgb
from engine import Engine
from synth.edits import base_image
from synth.proposal import features, reference


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("domain", choices=("visibility", "trainfit", "manifest"))
    p.add_argument("products", choices=PRODUCTS + EXPAND, nargs="+")
    args = p.parse_args()
    roles = {"visibility": ("hidden",), "trainfit": ("trainfit",), "manifest": ("fit", "dev")}[args.domain]
    engine = Engine()
    meta = {}
    for product in args.products:
        assert args.domain != "manifest" or product in PRODUCTS
        parts = product_rows(product, args.domain, roles=roles)
        seq = [r for k in roles for r in parts[k]]
        assert all(q.get("cohort") != "transfer" for q in seq)
        bank = reference(engine, product)
        arrays = []
        for row in seq:
            expired()
            image = base_image(load_rgb(row))
            prep = engine.prepare(image, taps=(16,))
            arrays.append(features(image, prep, bank))
        assert len(seq) == len(arrays)
        np.save(OUT / (product + ".npy"), np.asarray(arrays))
        meta[product] = [r["id"] for r in seq]
        print(product, len(seq))
    save("summary.json", dict(domain=args.domain, ids=meta))


if __name__ == "__main__":
    main()
