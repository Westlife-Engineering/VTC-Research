"""R08. Replace the 16 window-specific banks with the original B20 full bank."""

import argparse
import json
import numpy as np
import torch
import torch.nn.functional as F

from common import PRODUCTS, EXPAND, OUT, expired, parent_file, save
from engine import Engine, tensor_hash
from evidence.verify import groups
from focus.context import local, coarse
from focus.frozen import prepare, pool, read
from focus.patches import indices, project, raw, encode, crop, resample
from roles.data import load_rgb
from vision import prefix
from vision.grid import neighbors


def lookup(x, refs, far, ix):
    """Same native queries and references. Compute clipped and original supports."""
    n = len(ix)
    z = F.normalize(x.float().view(n * 4, -1), dim=-1)
    local = far.index_select(0, ix)
    unclipped, clipped = [], []
    for bank in refs:
        sim = (z @ bank.T).view(n, 4, 576, 4).amax(-1)
        sim.masked_fill_(local[:, None], -torch.inf)
        unclipped.append(sim.amax(-1))
        clipped.append(sim.index_select(2, ix).amax(-1))
    a, b = [(1 - torch.stack(values).amax(0)).amax(-1) for values in (unclipped, clipped)]
    assert torch.all(a <= b)
    return torch.stack((a, b))


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("product", choices=PRODUCTS + EXPAND)
    a = ap.parse_args()
    source = json.loads((OUT / "config.json").read_text())["parent_run_ids"][0]
    p = a.product
    rows, h, g, refs = groups(p)
    seq = rows + h
    x = raw(source, p, seq, 392)
    origin, block = project(x, 12)
    methods = ("native", "context", "normal", "first", "average")
    keys = tuple(f"{method}_{area}" for method in methods for area in ("halo", "clip"))
    save(
        "spec.json",
        dict(
            product=p,
            width=12,
            ids=[r["id"] for r in seq],
            refs=[r["id"] for r in refs],
            parts=keys,
            origin=np.repeat(origin[:, None], len(keys), axis=1).tolist(),
            block=block.tolist(),
            source=source,
            layer=20,
        ),
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    e = Engine()
    far = neighbors(672, e.device)
    pictures = [load_rgb(r) for r in refs]
    standard = coarse(e, pictures[0])[0]
    pairs = [prepare(e, im) for im in pictures]
    high = [ctx for ctx, _ in pairs]
    mean = pool(high)
    full_bank = torch.stack([prefix.normalized(v) for _, v in pairs])
    truth = json.loads(parent_file(source, f"{p}-672.json").read_text())["ref_sha"]
    assert tensor_hash(full_bank) == truth
    output = []
    with (OUT / "records.jsonl").open("x") as log:
        for i, r in enumerate(seq):
            expired()
            loc = tuple(map(int, origin[i]))
            ix = torch.tensor(indices(np.array(loc), 12), device=e.device)
            im = load_rgb(r)
            ctx, _ = coarse(e, im)
            scaled = resample(im, False)
            fields = (
                encode(e, crop(scaled, loc, 12)),
                local(e, scaled, ctx, loc, 12),
                local(e, scaled, standard, loc, 12),
                read(e, scaled, high[0], loc),
                read(e, scaled, mean, loc),
            )
            heat = torch.cat([lookup(v, full_bank, far, ix) for v in fields])
            assert torch.isfinite(heat).all()
            output.append(heat.cpu().numpy())
            print(json.dumps(dict(id=r["id"], sha=tensor_hash(heat))), file=log, flush=True)
            if i % 25 == 0:
                print(p, i, len(seq), flush=True)
    np.save(OUT / "maps.npy", np.stack(output))
    save(
        "summary.json",
        dict(
            product=p,
            count=len(output),
            bank_sha=truth,
            bank_mib=full_bank.numel() * 4 / 2**20,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )


if __name__ == "__main__":
    main()
