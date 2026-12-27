"""R16. Shared references, absolute positions. Separate address and high-frequency evidence."""

import argparse
import json
import numpy as np
import torch

from common import OUT, PRODUCTS, EXPAND, expired, save
from concordance.evaluate import donor
from engine import Engine, tensor_hash
from evidence.verify import groups
from focus.faithful import read
from focus.frozen import pool, prepare
from focus.patches import indices, resample, project, raw
from roles.data import load_rgb
from vision.grid import neighbors
from vision import prefix


def source(e, images, low):
    data = [prepare(e, resample(im, low)) for im in images]
    full = torch.stack([prefix.normalized(z).view(576, 4, -1) for _, z in data])
    ctx = pool([x for x, _ in data])
    return full, ctx


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("product", choices=PRODUCTS + EXPAND)
    a = ap.parse_args()
    p = a.product
    base = json.loads((OUT / "config.json").read_text())["parent_run_ids"][0]
    rows, h, g, refs = groups(p)
    seq = rows + h
    origin, block = project(raw(base, p, seq, 392), 12)
    alt = donor(seq)
    plan = ("blur", "matched", "reverse", "donor")
    variants = ("absolute", "mean_true")
    names = [key + "_" + v for key in plan for v in variants]
    origins = np.repeat(np.stack((origin, origin, 12 - origin, origin[alt]), 1), 2, axis=1)
    save(
        "spec.json",
        dict(
            product=p,
            width=12,
            ids=[r["id"] for r in seq],
            refs=[r["id"] for r in refs],
            parts=names,
            origin=origins.tolist(),
            block=block.tolist(),
            source=base,
            layer=20,
            donor=alt.tolist(),
        ),
    )
    e = Engine()
    torch.backends.cuda.matmul.allow_tf32 = False
    photos = [load_rgb(r) for r in refs]
    direct, low = [source(e, photos, q) for q in (False, True)]
    near = neighbors(336, e.device)
    out = []
    with (OUT / "records.jsonl").open("x") as log:
        for i, r in enumerate(seq):
            expired()
            im = load_rgb(r)
            data = [resample(im, q) for q in (False, True)]
            maps = []
            for k, key in enumerate(plan):
                loc = tuple(map(int, origins[i, 2 * k]))
                ix = torch.tensor(indices(np.array(loc), 12), device=e.device)
                full, ctx = low if key == "matched" else direct
                bank = full.index_select(1, ix).flatten(1, 2)
                for c in (None, ctx):
                    v = read(e, data[int(k < 2)], loc, c)
                    maps.append(prefix.visual_map(v, bank, near))
            heat = torch.stack(maps)
            assert torch.isfinite(heat).all()
            out.append(heat.cpu().numpy())
            print(json.dumps(dict(id=r["id"], sha=tensor_hash(heat))), file=log, flush=True)
            if i % 25 == 0:
                print(p, i, len(seq), flush=True)
    np.save(OUT / "maps.npy", np.stack(out))
    save("summary.json", dict(product=p, count=len(out), peak_mib=torch.cuda.max_memory_allocated() / 2**20))


if __name__ == "__main__":
    main()
