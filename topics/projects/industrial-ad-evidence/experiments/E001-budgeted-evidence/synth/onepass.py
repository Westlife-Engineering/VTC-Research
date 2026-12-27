"""D8. Single 392px visual encoding with independent block 16, 20, merger taps."""

import argparse
import json

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from common import OUT, PRODUCTS, EXPAND, expired, product_rows, save, parent_file
from engine import Engine
from roles.data import load_rgb
from synth.proposal import embed, features
from vision.grid import neighbors
from vision.prefix import start, advance, merger, normalized, visual_map, top2


def encode(e, row):
    image = load_rgb(row)
    st = start(e, image, 392)
    v16 = advance(e, st, 16).raster()
    v20 = advance(e, st, 20).raster()
    final = merger(e, advance(e, st, 32))
    return image.resize((392, 392), Image.Resampling.BICUBIC), dict(blocks={16: v16}, visual=final), v20


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("products", choices=PRODUCTS + EXPAND, nargs="+")
    args = parser.parse_args()
    (g02,) = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    e = Engine()
    far = neighbors(392, e.device)
    stats = {}
    for p in args.products:
        items = product_rows(p, "manifest" if p in PRODUCTS else "extension")
        hidden = product_rows(p, "visibility", roles=("hidden",))["hidden"]
        aux = product_rows(p, "trainfit", roles=("trainfit",))["trainfit"]
        seq = items["fit"] + items["dev"] + hidden + aux
        ctl = json.loads(parent_file(g02, f"pairs-{p}-392.json").read_text())
        assert ctl["ids"] + ctl["controls"] == [r["id"] for r in seq[: -len(aux)]]
        ref = [encode(e, r) for r in items["ref"]]
        bank = [F.normalize(torch.stack(arr), dim=-1) for arr in zip(*[embed(x) for _, x, _ in ref])]
        b20 = [normalized(v) for _, _, v in ref]
        feats, scores = [], []
        for row in seq:
            expired()
            image, x, y = encode(e, row)
            feats.append(features(image, x, bank))
            scores.append(top2(visual_map(y, b20, far)))
        preds = np.array(ctl["x"] + ctl["h"])[:, ctl["columns"].index("b20p.near")]
        delta = float(np.max(abs(np.array(scores[: len(preds)]) - preds)))
        assert delta < 1e-5
        np.save(OUT / (p + ".npy"), np.stack(feats))
        save(p + ".json", dict(ids=[r["id"] for r in seq], scores=scores))
        print(p, len(seq), delta)
        stats[p] = dict(n=len(seq), matched=len(preds), max_error=delta)
    save("summary.json", stats)


if __name__ == "__main__":
    main()
