"""R06. Fixed high-resolution normal keys and values for a crop's exterior."""

import argparse
import json
from functools import lru_cache

import torch
import numpy as np

from common import PRODUCTS, EXPAND, OUT, expired, save
from engine import Engine, tensor_hash
from evidence.verify import groups
from focus.context import coordinates, geometry, rotate
from focus.patches import crop, indices, project, raw, resample
from kernels import packed
from roles.data import load_rgb
from vision import prefix
from vision.grid import neighbors

PRODUCT_ORDER = PRODUCTS + EXPAND
NAMES = ("first", "eighth", "average", "foreign")


def prepare(e, image):
    """Keep pre-RoPE K,V in raster order at the two global layers."""
    state = packed.start(e, image, 672)
    pairs = {}
    for layer in (7, 15):
        block = e.vi.blocks[layer]
        attn = block.attn
        z = packed.advance(e, state, layer).raster().reshape(2304, -1)
        q, k, v = attn.qkv(block.norm1(z)).reshape(2304, 3, attn.num_heads, -1).unbind(1)
        pairs[layer] = (k.contiguous(), v.contiguous())
    full = packed.advance(e, state, 20).raster()
    return pairs, full


def pool(all_ctx):
    return {
        layer: tuple(torch.stack([ctx[layer][j].float() for ctx in all_ctx]).mean(0).half() for j in range(2))
        for layer in (7, 15)
    }


@lru_cache(None)
def exterior(device, origin):
    _, outside, _ = coordinates(origin, 12)
    return torch.tensor(outside, device=device)


def step(e, st, ctx, origin):
    assert st.layer in (7, 15)
    x = st.x
    n = len(x)
    _, cos, sin = geometry(e, origin, 12, False)
    outside = exterior(x.device, origin)
    block = e.vi.blocks[st.layer]
    mod = block.attn
    q, k, v = mod.qkv(block.norm1(x)).reshape(n, 3, mod.num_heads, -1).unbind(1)
    ext_k, ext_v = ctx[st.layer]
    q = rotate(q, cos[:n], sin[:n])
    k = rotate(torch.cat([k, ext_k.index_select(0, outside)]), cos, sin)
    v = torch.cat([v, ext_v.index_select(0, outside)])
    attn = packed.batch(q[None], k[None], v[None], None)
    y = x + mod.proj(attn.reshape(n, -1))
    st.x = y + block.mlp(block.norm2(y))
    st.layer += 1


def read(e, im, ctx, loc):
    st = packed.start(e, crop(im, loc, 12), 336)
    for layer in (7, 15):
        packed.advance(e, st, layer)
        step(e, st, ctx, loc)
    return packed.advance(e, st, 20).raster()


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("product", choices=PRODUCT_ORDER)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    p = a.product
    source = json.loads((OUT / "config.json").read_text())["parent_run_ids"][0]
    rows, h, g, refs = groups(p)
    other = PRODUCT_ORDER[(PRODUCT_ORDER.index(p) + 1) % len(PRODUCT_ORDER)]
    wrong = groups(other)[-1][0]
    seq = rows + h
    x = raw(source, p, seq, 392)
    origin, block = project(x, 12)
    if a.limit:
        seq = seq[: a.limit]
        assert all(r["role"] == "trainfit" for r in seq)
    save(
        "spec.json",
        dict(
            product=p,
            width=12,
            ids=[r["id"] for r in seq],
            refs=[r["id"] for r in refs],
            external=wrong["id"],
            other=other,
            parts=NAMES,
            origin=np.repeat(origin[: len(seq), None], 4, axis=1).tolist(),
            block=block[: len(seq)].tolist(),
            source=source,
            layer=20,
            limit=a.limit,
        ),
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    e = Engine()
    pictures = [resample(load_rgb(r), False) for r in refs]
    feature = [prepare(e, im) for im in pictures]
    all_ctx = [q[0] for q in feature]
    contexts = (all_ctx[0], all_ctx[7], pool(all_ctx), prepare(e, load_rgb(wrong))[0])
    far = neighbors(336, e.device)
    hashes, bank, checks = {}, {}, {}
    output = []
    with (OUT / "records.jsonl").open("x") as log:
        for i, r in enumerate(seq):
            expired()
            loc = tuple(map(int, origin[i]))
            if loc not in bank:
                bank[loc] = tuple(
                    torch.stack([prefix.normalized(read(e, v, ctx, loc)) for v in pictures])
                    for ctx in contexts
                )
                hashes[str(loc)] = [tensor_hash(v) for v in bank[loc]]
                # Compare the crop with its own full context to native full features.
                ix = torch.tensor(indices(np.asarray(loc), 12), device=e.device)
                same = prefix.normalized(feature[0][1].index_select(0, ix))
                own = bank[loc][0][0]
                angle = 1 - (own * same).sum(-1)
                assert torch.isfinite(angle).all()
                checks[str(loc)] = dict(
                    changed=int(torch.count_nonzero(own - same)),
                    cosine_error=float(angle.mean()),
                    worst=float(angle.max()),
                )
            image = resample(load_rgb(r), False)
            heat = torch.stack(
                [
                    prefix.visual_map(read(e, image, ctx, loc), b, far)
                    for ctx, b in zip(contexts, bank[loc], strict=True)
                ]
            )
            assert torch.isfinite(heat).all()
            output.append(heat.cpu().numpy())
            print(json.dumps(dict(id=r["id"], sha=tensor_hash(heat))), file=log, flush=True)
            if i % 25 == 0:
                print(p, i, len(seq), len(bank), flush=True)
    data = np.stack(output)
    np.save(OUT / "maps.npy", data)
    save("bank.json", hashes)
    save(
        "summary.json",
        dict(product=p, count=len(data), checks=checks, peak_mib=torch.cuda.max_memory_allocated() / 2**20),
    )


if __name__ == "__main__":
    main()
