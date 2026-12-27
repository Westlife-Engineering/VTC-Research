"""M07. Match nested normal supports with one FP32 dot matrix per layer."""

import argparse
import torch
import torch.nn.functional as F
import numpy as np

from common import OUT, expired, save, sha
from contrast.score import P, NAMES, load as m02
from contrast.standalone import VisualOnly
from evidence.verify import groups
from roles.data import load_rgb
from scorecard import parents, read, table
from vision import prefix

LAYERS = (8, 12, 16, 18, 20, 23)
SIDES = (392, 672)
SUPPORT = ("cell", "local", "global")


class Bank:
    def __init__(self, states, side):
        z = F.normalize(torch.stack(states).float(), dim=-1)
        n = (side // 28) ** 2
        assert z.shape == (8, n, 4, 1280)
        self.keys = z.permute(1, 0, 2, 3).contiguous().view(n, 32, 1280)
        self.n = n
        ix = torch.arange(n, device=z.device)
        g = side // 28
        coords = torch.stack((ix // g, ix % g), -1)
        self.radius = (coords[:, None] - coords).abs().amax(-1)
        self.far = self.radius > 1

    def __call__(self, x, verify=False):
        q = F.normalize(x.float(), dim=-1)
        n = self.n
        assert q.shape == (n, 4, 1280)
        dots = q.view(-1, 1280) @ self.keys.view(-1, 1280).T
        best = dots.view(n, 4, n, 32).amax(-1)
        cell = best.diagonal(dim1=0, dim2=2).T
        local = best.masked_fill(self.far[:, None], -torch.inf).amax(-1)
        glob, source = best.max(-1)
        dist = 1 - torch.stack((cell, local, glob))
        if verify:
            for i in (0, n // 2 + int(n**0.5) // 2, n - 1):
                for k, r in enumerate((0, 1, n)):
                    pool = self.keys[self.radius[i] <= r].reshape(-1, 1280)
                    alt = 1 - (pool[None] * q[i, :, None]).sum(-1).amax(-1)
                    assert torch.max(torch.abs(alt - dist[k, i])) <= 3.0e-6
        return dist, source.to(torch.int16)


def encode(e, row, side):
    st = prefix.start(e, load_rgb(row), side)
    return [prefix.advance(e, st, k).raster() for k in LAYERS]


def collect(e, job, p, size, side, pilot):
    name, w, tower, rows, h, g, target, _ = m02(job)
    assert (name, w, tower) == (p, side, size)
    items = (rows + h)[:3] if pilot else (rows + h)
    refs = groups(p)[3]
    encoded = [encode(e, r, side) for r in refs]
    banks = [Bank(states, side) for states in zip(*encoded, strict=True)]
    del encoded
    shape = (len(items), len(LAYERS), len(SUPPORT), (side // 28) ** 2, 4)
    heat = np.empty(shape, np.float32)
    nearest = np.empty(shape[:2] + shape[3:], np.int16)
    log = []
    for i, row in enumerate(items):
        expired()
        x = encode(e, row, side)
        data = [bank(t, i == 0) for bank, t in zip(banks, x, strict=True)]
        heat[i] = torch.stack([a for a, b in data]).cpu().numpy()
        nearest[i] = torch.stack([b for a, b in data]).cpu().numpy()
        assert np.isfinite(heat[i]).all() and np.all(heat[i, :, :-1] >= heat[i, :, 1:])
        log.append(dict(product=p, id=row["id"], sha=sha(heat[i].tobytes()), match=sha(nearest[i].tobytes())))
        if i % 50 == 0:
            print(p, size, side, i, len(items), flush=True)
    delta = abs(heat[:, :, 1].max(-1) - target[: len(items), [NAMES.index(f"b{k}") for k in LAYERS]])
    assert delta.max() <= 3.0e-6
    key = f"{p}.{side}"
    np.save(OUT / (key + ".npy"), heat)
    np.save(OUT / (key + ".nearest.npy"), nearest)
    audit = []
    for i, layer in enumerate(LAYERS):
        d = delta[:, i]
        audit.append(
            dict(
                product=p,
                size=size,
                side=side,
                depth=layer,
                maxerr=float(d.max()),
                mismatch=int((d != 0).sum()),
                entries=d.size,
                images=int((d != 0).any(1).sum()),
            )
        )
    print(key, "m02", int((delta != 0).sum()), float(delta.max()), flush=True)
    cfg = dict(
        source=job,
        ids=[r["id"] for r in items],
        refs=[r["id"] for r in refs],
        bank_sha=[sha(b.keys.cpu().numpy().tobytes()) for b in banks],
    )
    return log, audit, cfg


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("size", choices=["3B", "7B"])
    ap.add_argument("side", type=int, choices=SIDES)
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    base, source = parents()[:2]
    e = VisualOnly(source, a.size)
    assert not torch.backends.cuda.matmul.allow_tf32
    index = read(base)["index"]
    logs, audit, configs = [], [], {}
    for p in (P[:1] if a.pilot else P):
        job = index[p][str(a.side)][a.size]
        entries, diff, cfg = collect(e, job, p, a.size, a.side, a.pilot)
        logs.extend(entries)
        audit.extend(diff)
        configs[p] = cfg
    table("checks.csv", logs)
    table("audit.csv", audit)
    save(
        "design.json",
        dict(
            m02=base,
            source=source,
            size=a.size,
            side=a.side,
            layers=LAYERS,
            support=SUPPORT,
            index=configs,
            pilot=a.pilot,
            feature="FP16",
            cosine="FP32 no TF32",
        ),
    )
    save(
        "summary.json",
        dict(
            size=a.size,
            side=a.side,
            n=len(logs),
            products=len(configs),
            pilot=a.pilot,
            maxerr=max(r["maxerr"] for r in audit),
            mismatch=sum(r["mismatch"] for r in audit),
            entries=sum(r["entries"] for r in audit),
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )


if __name__ == "__main__":
    main()
