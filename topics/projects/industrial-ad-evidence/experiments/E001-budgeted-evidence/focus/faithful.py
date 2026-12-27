"""R11. A crop on the exact full grid. Only the exterior KV source is replaced."""

import argparse
import json
from functools import lru_cache

import numpy as np
import torch

from common import PRODUCTS, EXPAND, OUT, expired, save
from engine import Engine, tensor_hash
from evidence.verify import groups
from focus.context import coordinates
from focus.frozen import prepare, pool, PRODUCT_ORDER
from focus.patches import crop, resample, indices, project, raw
from focus.precision import reorder
from kernels import packed
from roles.data import load_rgb
from vision.grid import neighbors
from vision import prefix


@lru_cache(None)
def grid672(e):
    grid = torch.tensor([[1, 48, 48]], device=e.device)
    rot = e.vi.rot_pos_emb(grid)
    order, _ = e.vi.get_window_index(grid)
    order = (order.to(e.device)[:, None] * 4 + torch.arange(4, device=e.device)).flatten()
    v = rot.index_select(0, order)
    v = torch.cat([v, v], -1)[:, None]
    return order, (v.cos(), v.sin())


@lru_cache(None)
def geometry(e, loc):
    order, rot = grid672(e)
    tab = torch.tensor(coordinates(loc, 12)[0], device=e.device)
    ix = order.argsort()[tab]
    return tuple(q.index_select(0, ix).squeeze(1) for q in rot)


def embedded(e, scaled, loc):
    st = packed.start(e, crop(scaled, loc, 12), 336)
    st.rotary = geometry(e, loc)
    return st


def read(e, scaled, loc, ctx):
    st = embedded(e, scaled, loc)
    if ctx is not None:
        order, rot = grid672(e)
        for layer in (7, 15):
            packed.advance(e, st, layer)
            reorder(e, st, ctx, loc, order, rot)
    return packed.advance(e, st, 20).raster()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("product", choices=PRODUCTS + EXPAND)
    parser.add_argument("--limit", type=int)
    a = parser.parse_args()
    p = a.product
    prior = json.loads((OUT / "config.json").read_text())["parent_run_ids"][0]
    rows, h, g, refs = groups(p)
    other = PRODUCT_ORDER[(PRODUCT_ORDER.index(p) + 1) % len(PRODUCT_ORDER)]
    wrong = groups(other)[-1][0]
    seq = rows + h
    origin, block = project(raw(prior, p, seq, 392), 12)
    if a.limit:
        seq = seq[: a.limit]
        assert all(r["role"] == "trainfit" for r in seq)
    fields = ("absolute", "one_true", "eight_true", "mean_true", "foreign_true", "oracle")
    save(
        "spec.json",
        dict(
            product=p,
            width=12,
            ids=[r["id"] for r in seq],
            refs=[r["id"] for r in refs],
            other=wrong["id"],
            parts=fields,
            origin=np.repeat(origin[: len(seq), None], len(fields), axis=1).tolist(),
            block=block[: len(seq)].tolist(),
            layer=20,
            source=prior,
            limit=a.limit,
        ),
    )
    e = Engine()
    torch.backends.cuda.matmul.allow_tf32 = False
    refs = [prepare(e, load_rgb(r)) for r in refs]
    full = torch.stack([prefix.normalized(z).view(576, 4, -1) for _, z in refs])
    ctx = [v for v, _ in refs]
    kinds = (None, ctx[0], ctx[7], pool(ctx), prepare(e, load_rgb(wrong))[0])
    near = neighbors(336, e.device)
    exact = 0
    output = []
    with (OUT / "records.jsonl").open("x") as log:
        for i, r in enumerate(seq):
            expired()
            loc = tuple(map(int, origin[i]))
            ix = torch.tensor(indices(np.array(loc), 12), device=e.device)
            same = full.index_select(1, ix).flatten(1, 2)
            image = resample(load_rgb(r), False)
            candidates = [read(e, image, loc, kind) for kind in kinds]
            # Audit-only full query KV, never passed to any candidate.
            own, baseline = prepare(e, image)
            self_replay = read(e, image, loc, own)
            expected = baseline.index_select(0, ix)
            diff = int((self_replay != expected).sum())
            exact += int(diff == 0)
            candidates.append(self_replay)
            values = torch.stack([prefix.visual_map(v, same, near) for v in candidates])
            assert torch.isfinite(values).all()
            output.append(values.cpu().numpy())
            print(json.dumps(dict(id=r["id"], changed=diff, sha=tensor_hash(values))), file=log, flush=True)
            if i % 25 == 0:
                print(p, i, len(seq), exact, flush=True)
    np.save(OUT / "maps.npy", np.stack(output))
    save(
        "summary.json",
        dict(product=p, count=len(output), exact=exact, peak_mib=torch.cuda.max_memory_allocated() / 2**20),
    )


if __name__ == "__main__":
    main()
