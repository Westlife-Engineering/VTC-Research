"""R03. Use the first pass to supply context to the second pass at global blocks only."""

import argparse
from functools import lru_cache
import json
from time import perf_counter

import numpy as np
import torch
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import rotate_half

from common import PRODUCTS, EXPAND, OUT, expired, save
from engine import Engine, tensor_hash
from evidence.verify import groups
from focus.patches import resample, crop, raw, project, indices, encode
from kernels import packed
from roles.data import load_rgb
from vision.grid import neighbors
from vision import prefix


def coordinates(origin, width):
    """Child patch indices, raster for global keys, packed window order for local queries."""
    yy, xx = np.indices((48, 48))

    def child(y, x, grid):
        return ((y // 2) * grid + x // 2) * 4 + (y % 2) * 2 + x % 2

    high = child(yy, xx, 24)
    oy, ox = np.asarray(origin) * 2

    def nearest(u, left):
        # Only admit first-pass centers in the exterior. A high-resolution
        # border pixel can otherwise round to a first-pass patch inside it.
        base = (2 * u + 1) * 28 // 96
        border = int((left * 28 + 24) // 48)
        if left > 0:
            base = np.where(u < left, np.minimum(base, border - 1), base)
        if left + 24 < 48:
            base = np.where(u >= left + 24, np.maximum(base, border + 14), base)
        return base

    assert width == 12
    first = child(nearest(yy, oy), nearest(xx, ox), 14)
    inside = (yy >= oy) & (yy < oy + 2 * width) & (xx >= ox) & (xx < ox + 2 * width)
    y, x = yy[inside] - oy, xx[inside] - ox
    local = child(y, x, width)
    win = local.reshape(-1) // 4
    packed_idx = ((win // width // 4) * (width // 4) + win % width // 4) * 64
    packed_idx += ((win // width % 4) * 4 + win % 4) * 4 + local % 4
    tab = np.empty((len(local),), dtype=int)
    tab[packed_idx] = high[inside]
    ext = np.argsort(high[~inside])
    outside = high[~inside][ext]
    parent = first[~inside][ext]
    assert len(np.unique(tab)) == width**2 * 4 and len(np.unique(parent)) == 588
    assert np.array_equal(np.sort(np.r_[tab, outside]), np.arange(2304))
    return tab, outside, parent


@lru_cache(None)
def geometry(e, origin, width, reverse):
    local, external, parent = coordinates(origin, width)
    device = e.device
    grid = torch.tensor([[1, 48, 48]], device=device)
    vec = e.vi.rot_pos_emb(grid)
    rot = torch.cat((vec, vec), -1)
    order = torch.tensor(np.r_[local, external], device=device)
    rot = rot.index_select(0, order)[:, None]
    idx = torch.tensor(
        np.r_[np.arange(len(local)), len(local) + (parent[::-1] if reverse else parent)], device=device
    )
    return idx, rot.cos(), rot.sin()


def rotate(t, cos, sin):
    x = t.float()
    return (x * cos + rotate_half(x) * sin).to(t.dtype)


def global_step(e, st, ctx, origin, width, reverse):
    """Interior queries attend to all local keys plus resampled first-pass exterior keys."""
    assert st.layer in (7, 15)
    x = st.x
    n = len(x)
    idx, cos, sin = geometry(e, tuple(map(int, origin)), width, reverse)
    block = e.vi.blocks[st.layer]
    mod = block.attn
    joined = torch.cat([x, ctx.reshape(-1, x.shape[-1])], dim=0)
    q, k, v = mod.qkv(block.norm1(joined)).reshape(len(joined), 3, mod.num_heads, -1).unbind(1)
    q = rotate(q[:n], cos[:n], sin[:n])
    k = rotate(k.index_select(0, idx), cos, sin)
    v = v.index_select(0, idx)
    attn = packed.batch(q[None], k[None], v[None], None)
    y = x + mod.proj(attn.reshape(n, -1))
    st.x = y + block.mlp(block.norm2(y))
    st.layer += 1


def local(e, im, ctx, origin, width, reverse=False):
    patch = crop(im, origin, width)
    st = packed.start(e, patch, width * 28)
    for layer in (7, 15):
        packed.advance(e, st, layer, tile=None)
        global_step(e, st, ctx[layer], origin, width, reverse)
    return packed.advance(e, st, 20, tile=None).raster()


def coarse(e, im):
    st = packed.start(e, im, 392)
    ctx = {}
    for layer in (7, 15):
        ctx[layer] = packed.advance(e, st, layer, tile=0).raster()
    return ctx, packed.advance(e, st, 20, tile=0).raster()


def fields(e, scaled, ctx, full, normal, origin, width):
    ix = torch.tensor(indices(np.asarray(origin), width), device=e.device)
    return (
        local(e, scaled, ctx, origin, width),
        local(e, scaled, ctx, origin, width, reverse=True),
        local(e, scaled, normal, origin, width),
        full.index_select(0, ix),
    )


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("product", choices=PRODUCTS + EXPAND)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    p, width = args.product, 12
    source = json.loads((OUT / "config.json").read_text())["parent_run_ids"][0]
    rows, h, g, ref = groups(p)
    seq = rows + h
    x = raw(source, p, seq, 392)
    y = raw(source, p, seq, 672)
    origin, block = project(x, width)
    if args.limit:
        seq = seq[: args.limit]
        assert all(r["role"] == "trainfit" for r in seq)
    names = ("context", "reverse", "normal", "clipped")
    save(
        "spec.json",
        dict(
            product=p,
            width=width,
            ids=[r["id"] for r in seq],
            refs=[r["id"] for r in ref],
            parts=names,
            origin=np.repeat(origin[: len(seq), None], 4, axis=1).tolist(),
            block=block[: len(seq)].tolist(),
            source=source,
            layer=20,
            limit=args.limit,
        ),
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    e = Engine()
    far = neighbors(width * 28, e.device)
    db, anchors, hi_refs = [], [], []
    for r in ref:
        im = load_rgb(r)
        ctx, first = coarse(e, im)
        anchors.append(prefix.normalized(first))
        large = resample(im, False)
        full = encode(e, large)
        hi_refs.append(prefix.normalized(full))
        db.append((large, ctx, full))
    normal = db[0][1]
    masks = [neighbors(side, e.device) for side in (392, 672)]
    bank, hashes = {}, {}
    output = []
    t0 = perf_counter()
    with (OUT / "records.jsonl").open("x") as log:
        for i, r in enumerate(seq):
            expired()
            loc = tuple(map(int, origin[i]))
            if loc not in bank:
                cases = [fields(e, *case, normal, loc, width) for case in db]
                bank[loc] = tuple(torch.stack([prefix.normalized(v) for v in arm]) for arm in zip(*cases))
                hashes[str(loc)] = [tensor_hash(v) for v in bank[loc]]
                del cases
            im = load_rgb(r)
            scaled = resample(im, False)
            ctx, first = coarse(e, im)
            full = encode(e, scaled)
            a = prefix.visual_map(first, anchors, masks[0])
            b = prefix.visual_map(full, hi_refs, masks[1])
            assert np.array_equal(a.cpu().numpy(), x[i]) and np.array_equal(b.cpu().numpy(), y[i])
            arms = fields(e, scaled, ctx, full, normal, loc, width)
            values = torch.stack([prefix.visual_map(v, m, far) for v, m in zip(arms, bank[loc], strict=True)])
            output.append(values.cpu().numpy())
            print(json.dumps(dict(id=r["id"], sha=tensor_hash(values))), file=log, flush=True)
            if i % 25 == 0:
                print(p, i + 1, len(seq), len(bank), round(perf_counter() - t0, 2))
    data = np.stack(output)
    assert data.shape == (len(seq), 4, width**2) and np.isfinite(data).all()
    save("bank.json", hashes)
    np.save(OUT / "maps.npy", data)
    save(
        "summary.json",
        dict(
            product=p, count=len(data), origins=len(bank), peak_mib=torch.cuda.max_memory_allocated() / 2**20
        ),
    )


if __name__ == "__main__":
    main()
