"""280 only. Retain alternative patch matches within the winning reference."""

import numpy as np
import torch
import torch.nn.functional as F
from common import OUT, expired, parent_file, save, sha
from contrast.score import P
from evidence.verify import groups
from fastpixels import prepare, device_rgb
from roles.data import load_rgb
from scorecard import parents, read, table
from smalltower.check_peaks import Several, stores
from smalltower.encoder import Small
from smalltower.peaks import raster
from smalltower.service import upload

N = 20
COUNT = N * N
FROZEN = {"bottle_cap": [(4, 11, 8)], "usb_adaptor": [(7, 11, 13), (7, 11, 12)]}


def probes(p):
    rng = np.random.default_rng([2812, P.index(p)])
    return (
        FROZEN.get(p, [])
        + [(0, 0, 0), (7, 19, 19)]
        + [(int(rng.integers(8)), int(rng.integers(N)), int(rng.integers(N))) for _ in range(4)]
    )


def measure(p, job, program):
    rows, h, g, ref = groups(p)
    order = rows + h
    prior = read(job, p + ".json")
    assert prior["ids"] == [r["id"] for r in order] and prior["refs"] == [r["id"] for r in ref]
    with np.load(parent_file(job, p + ".npz")) as f:
        d, w = f["dist"], f["where"]
    bank = stores(program, [device_rgb(load_rgb(r)) for r in ref])[12]
    rev = raster(bank.index, N)
    inv = rev.argsort()
    index = torch.arange(COUNT, device="cuda")
    alt = []
    coords = []
    checks = []
    # Scrutinize dense deletion at the first training row, the two historical normal rows and one arbitrary row.
    sample = sorted(set([0, 16, 19, 54, len(order) - 1]))
    for i, row in enumerate(order):
        expired()
        (f,) = upload(program, device_rgb(load_rgb(row)))
        q = F.normalize(f.float().view(-1, 384), dim=-1)
        c = q @ bank.keys.T
        grouped = (
            c.view(COUNT, COUNT // 4, 8, 4).permute(0, 2, 1, 3).reshape(COUNT, 8, COUNT).index_select(0, rev)
        )
        top, pos = grouped.max(-1)
        np.testing.assert_array_equal((1 - top).cpu().numpy(), d[i])
        np.testing.assert_array_equal(inv[pos].cpu().numpy(), w[i])
        best = (1 - top).argmin(-1)
        take = grouped[index, best]
        score, within = torch.sort(take, dim=-1, descending=True, stable=True)
        near = inv[within[:, :10]]
        alt.append((1 - score[:, :10]).cpu().numpy())
        coords.append(near.cpu().numpy().astype(np.uint16))
        if i in sample:
            distances = 1 - grouped.index_select(2, rev)
            for j, y, x in probes(p):
                for radius in (0, 1):
                    clone = distances.clone()
                    erase = ((index // N - y).abs() <= radius) & ((index % N - x).abs() <= radius)
                    clone[:, j, erase] = float("inf")
                    checks.append(clone.amin(dim=(1, 2)).cpu().numpy())
    values = np.stack(alt)
    indices = np.stack(coords)
    np.testing.assert_array_equal(values[:, :, 0], d.min(2))
    np.testing.assert_array_equal(
        indices[:, :, 0], np.take_along_axis(w, d.argmin(2)[:, :, None], axis=2)[:, :, 0]
    )
    assert np.all(np.diff(values, axis=2) >= 0) and np.isfinite(values).all()
    assert np.all(np.diff(np.sort(indices, axis=2).astype(int), axis=2) > 0)
    data = dict(within=values, coords=indices, checks=np.stack(checks))
    np.savez_compressed(OUT / (p + ".npz"), **data)
    save(
        p + ".json",
        dict(
            ids=prior["ids"],
            refs=prior["refs"],
            sample=sample,
            probes=probes(p),
            digest={k: sha(a.tobytes()) for k, a in data.items()},
        ),
    )
    print(p, len(order), len(checks), flush=True)
    return dict(
        product=p,
        rows=len(order),
        queries=values.shape[0] * COUNT,
        dense_checks=len(checks),
        max_gap=float(np.diff(values, axis=2).max()),
    )


@torch.inference_mode()
def main():
    asset, job = parents()[:2]
    assert read(job)["side"] == 280 and asset == read(job)["asset"]
    prepare(280)
    program = Several(Small(asset), 280, (12,))
    rec = [measure(p, job, program) for p in P]
    table("by.csv", rec)
    save(
        "summary.json",
        dict(
            asset=asset,
            source=job,
            products=P,
            nn=10,
            side=280,
            raw_verified=True,
            checks=sum(r["dense_checks"] for r in rec),
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )


if __name__ == "__main__":
    main()
