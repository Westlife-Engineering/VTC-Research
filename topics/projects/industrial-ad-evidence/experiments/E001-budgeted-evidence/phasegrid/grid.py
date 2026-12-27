"""DINO7. Independent fixed query/reference phases after a dense 2x encoder."""

import argparse
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from common import OUT, expired, save, sha
from contrast.score import P
from evidence.verify import groups
from roles.data import load_rgb
from scorecard import read, parents, table
from smalltower.encoder import Small, TAPS
from smalltower.score import load as prior

LEVEL = 12
INPUTS = ("up", "native")


def resize(im, side):
    return im.resize((side, side), Image.Resampling.BICUBIC)


def features(model, row, side):
    im = load_rgb(row)
    small = resize(im, side)

    def extract(rgb, w):
        return model.features(rgb, w, (LEVEL,))[LEVEL]

    return extract(im, side), extract(small, side * 2), extract(im, side * 2)


def memory(states):
    z = F.normalize(torch.stack(states).float(), dim=-1)
    return z.permute(1, 0, 2, 3).reshape(-1, z.shape[-1]).contiguous()


def phases(x, keys):
    n, k, d = x.shape
    assert k == 4 and keys.shape == (n * 8 * 4, d)
    q = F.normalize(x.float(), dim=-1).reshape(-1, d)
    dots = (q @ keys.T).view(n, 4, n * 8, 4)
    return 1 - dots.amax(2)


def check(data, small, large):
    assert np.array_equal(data[0].min(-1), small)
    assert np.array_equal(data[-1].min(-1), large)
    assert all(np.isfinite(value).all() for value in data)


def collect(net, source, p, side, pilot):
    rows, h, g, ref = groups(p)
    items = (rows + h)[:3] if pilot else rows + h
    gold = {}
    jobs = {}
    for w in (side, side * 2):
        job = source["index"][p][str(w)]
        cfg = read(job, "design.json")
        assert cfg["ids"] == [r["id"] for r in rows + h] and cfg["refs"] == [r["id"] for r in ref]
        gold[w] = prior(job, "half", w)[:, TAPS.index(LEVEL), cfg["support"].index("global")]
        jobs[w] = job
    bank = [memory(values) for values in zip(*(features(net, r, side) for r in ref), strict=True)]
    n = (side // 14) ** 2
    result = np.empty((len(items), 2, 2, n, 4, 4), np.float32)
    audit = []
    for i, row in enumerate(items):
        expired()
        x = features(net, row, side)
        lo = phases(x[0], bank[0]).cpu().numpy()
        hi = torch.stack([phases(a, b) for a in x[1:] for b in bank[1:]]).cpu().numpy()
        check([lo, *hi], gold[side][i], gold[2 * side][i])
        result[i] = hi.reshape(2, 2, n, 4, 4)
        audit.append(
            dict(product=p, id=row["id"], sha=sha(result[i].tobytes()), low=sha(lo.min(-1).tobytes()))
        )
        if i % 100 == 0:
            print(side, p, i, len(items), flush=True)
    np.save(OUT / (p + ".npy"), result)
    return (
        dict(
            index=jobs,
            ids=[r["id"] for r in items],
            refs=[r["id"] for r in ref],
            normal=[sha(x.cpu().numpy().tobytes()) for x in bank],
        ),
        audit,
    )


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("side", type=int, choices=(336, 392))
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    curve, source = parents()[:2]
    net = Small(read(source)["asset"], torch.float16)
    index, log = {}, []
    for p in (P[:1] if args.pilot else P):
        index[p], records = collect(net, read(curve), p, args.side, args.pilot)
        log.extend(records)
    table("checks.csv", log)
    save(
        "design.json",
        dict(
            curve=curve,
            model=source,
            index=index,
            side=args.side,
            inputs=INPUTS,
            shape="image,query source,reference source,high merged cell,query phase,reference phase",
            phase="00,01,10,11 in row-major order within one 2x2 group",
            depth=LEVEL,
        ),
    )
    save(
        "summary.json",
        dict(
            side=args.side,
            n=len(log),
            pilot=args.pilot,
            depth=LEVEL,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            audit="Exact DINO3a FP32 global distance per low and high patch. Source encoder FP16.",
        ),
    )


if __name__ == "__main__":
    main()
