"""R01. Fixed phase, same physical support and product-specific eight-reference banks."""

import argparse
import json
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from common import EXPAND, PRODUCTS, OUT, expired, parent_file, save
from concordance.evaluate import donor
from engine import Engine, tensor_hash
from evidence.verify import groups
from kernels import packed
from roles.data import load_rgb
from vision.grid import neighbors
from vision import prefix


def project(low, width):
    """Address by the center of the strongest 392 cell, without using any high data."""
    assert width in (4, 8, 12, 16) and low.shape[-1] == 196
    grid = np.asarray(low).argmax(axis=-1)
    centers = np.stack([grid // 14, grid % 14], -1)
    point = (2 * centers + 1) * 24 // 28
    block = point // 4 * 4
    origin = np.clip((point - (width // 2) + 2) // 4 * 4, 0, 24 - width)
    assert np.all(origin <= block) and np.all(block + 4 <= origin + width)
    return origin, block


def indices(origins, width):
    a = np.arange(width)
    grid = np.asarray(origins)[..., None, None, :]
    return ((grid[..., 0] + a[:, None]) * 24 + grid[..., 1] + a).reshape(*grid.shape[:-3], width**2)


def resample(image, lowpass):
    if lowpass:
        image = image.resize((392, 392), Image.Resampling.BICUBIC)
    return image.resize((672, 672), Image.Resampling.BICUBIC)


def crop(image, origin, width):
    top, left = np.array(origin, dtype=int) * 28
    assert image.size == (672, 672) and top >= 0 and left >= 0
    assert max(top, left) + width * 28 <= 672
    return image.crop((left, top, left + width * 28, top + width * 28))


def encode(e, image, layer=20):
    side = image.width
    assert image.width == image.height and side % 112 == 0
    state = packed.start(e, image, side)
    return packed.advance(e, state, layer, tile=None).raster()


def build(e, refs, origin, width, layer=20):
    return torch.stack([prefix.normalized(encode(e, crop(im, origin, width), layer)) for im in refs])


def raw(source, p, seq, side):
    control = json.loads(parent_file(source, f"{p}-{side}.json").read_text())
    assert control["ids"] == [r["id"] for r in seq] and control["channels"][0] == "direct"
    return np.load(parent_file(source, f"{p}-{side}.npy"))[:, 0].copy()


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("product", choices=PRODUCTS + EXPAND)
    ap.add_argument("--width", type=int, choices=(4, 8, 12, 16), default=12)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    p, width = args.product, args.width
    runs = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    source = runs[0]
    rows, h, g, refs = groups(p)
    seq = rows + h
    x = raw(source, p, seq, 392)
    origin, block = project(x, width)
    if args.limit:
        seq = seq[: args.limit]
        assert all(r["role"] == "trainfit" for r in seq)
        origin, block = origin[: len(seq)], block[: len(seq)]
    alt = donor(seq)
    names = ("native", "lowpass", "opposite", "other")
    origins = np.stack([origin, origin, 24 - width - origin, origin[alt]], axis=1)
    assert np.all((origins % 4) == 0)
    save(
        "spec.json",
        dict(
            product=p,
            width=width,
            ids=[r["id"] for r in seq],
            refs=[r["id"] for r in refs],
            parts=names,
            origin=origins.tolist(),
            block=block.tolist(),
            donor=alt.tolist(),
            source=source,
            layer=20,
            limit=args.limit,
        ),
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    e = Engine()
    far = neighbors(width * 28, e.device)
    pictures = [load_rgb(r) for r in refs]
    refs_scaled = {kind: [resample(im, kind) for im in pictures] for kind in (True, False)}
    bank, bank_hash = {}, {}
    out, stats = [], dict()
    start = perf_counter()
    with (OUT / "records.jsonl").open("x") as log:
        for i, r in enumerate(seq):
            expired()
            im = load_rgb(r)
            scaled = [resample(im, kind) for kind in (False, True)]
            case = {}
            maps = []
            for key, loc in zip(names, origins[i], strict=True):
                low = key == "lowpass"
                addr = (low, *map(int, loc))
                if addr not in bank:
                    bank[addr] = build(e, refs_scaled[low], loc, width)
                    bank_hash[str(addr)] = tensor_hash(bank[addr])
                if addr not in case:
                    x = encode(e, crop(scaled[low], loc, width))
                    case[addr] = prefix.visual_map(x, bank[addr], far).cpu()
                maps.append(case[addr])
            arr = torch.stack(maps)
            out.append(arr.numpy())
            print(
                json.dumps(dict(id=r["id"], sha=tensor_hash(arr), positions=len(case))), file=log, flush=True
            )
            if i % 25 == 0:
                print(p, i + 1, len(seq), len(bank), round(perf_counter() - start, 2), flush=True)
    data = np.stack(out)
    assert data.shape == (len(seq), 4, width**2) and np.isfinite(data).all()
    np.save(OUT / "maps.npy", data)
    save("bank.json", bank_hash)
    stats.update(
        product=p,
        width=width,
        queries=len(data),
        bank_count=len(bank),
        memory_mib=sum(v.numel() * v.element_size() for v in bank.values()) / 2**20,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        wall=perf_counter() - start,
    )
    save("summary.json", stats)


if __name__ == "__main__":
    main()
