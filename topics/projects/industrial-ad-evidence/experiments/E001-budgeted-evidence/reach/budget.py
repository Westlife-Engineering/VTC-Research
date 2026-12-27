"""M07b. Same number of reference positions with different spatial priors."""

import argparse
import torch
import torch.nn.functional as F
import numpy as np
from accelerated.front import Layout
from common import OUT, expired, save, sha
from contrast.score import P
from contrast.standalone import VisualOnly
from evidence.verify import groups
from reach.grid import SIDES, LAYERS
from reach.score import load
from roles.data import load_rgb
from scorecard import parents, read, table
from smalltower.encoder import Small, TAPS
from smalltower.score import load as dino

SEEDS = (107, 209, 351, 491)
DEPTHS = {"DINO2": (12,), "3B": (20,), "7B": (16, 20)}


def supports(side):
    g = side // 28
    n = g * g
    ids = np.arange(n)
    xy = np.stack([ids // g, ids % g], 1)
    dist = np.max(abs(xy[:, None] - xy[None]), -1)
    masks = {"cell": dist == 0, "local": dist <= 1, "global": dist <= g, "near5": dist <= 2}
    for seed in SEEDS:
        keys = np.random.default_rng([72071, seed, side]).random((n, n))
        for span, base in ((3, "local"), (5, "near5")):
            for kind, anchor in (("random", -1), ("anchor", 0), ("hybrid", 1)):
                if span == 3 and kind == "hybrid":
                    continue
                order = np.argsort(np.argsort(np.where(dist <= anchor, -1.0, keys), axis=1), axis=1)
                use = order < masks[base].sum(1, keepdims=True)
                assert np.array_equal(use.sum(1), masks[base].sum(1))
                assert use[dist <= anchor].all()
                masks[f"{kind}{span}.s{seed}"] = use
                if span == 5 and kind != "hybrid":
                    assert np.all(masks[f"{kind}3.s{seed}"] <= use)
    return masks


class Positions:
    def __init__(self, side, device):
        masks = supports(side)
        self.labels = list(masks)
        counts = np.stack([m.sum(-1) for m in masks.values()])
        self.profile = [
            dict(arm=k, lo=int(a.min()), hi=int(a.max()), mean=float(a.mean()), sha=sha(m.tobytes()))
            for (k, m), a in zip(masks.items(), counts, strict=True)
        ]
        include = np.stack([m for key, m in masks.items() if key != "global"], axis=1)
        take = np.argsort(~include, axis=-1, kind="stable")[:, :, :25].copy()
        present = np.take_along_axis(include, take, -1)
        self.ix = torch.tensor(take, device=device)
        self.exclude = torch.tensor(~present, device=device)

    def evaluate(self, keys, x):
        n, _, d = x.shape
        q = F.normalize(x.float(), dim=-1)
        best = (q.view(-1, d) @ keys.T).view(n, 4, n, 32).amax(-1)
        full, nearest = best.max(-1)
        ix = self.ix.reshape(n, 1, -1).expand(-1, 4, -1)
        sub = best.gather(-1, ix).reshape(n, 4, -1, 25)
        res = sub.masked_fill(self.exclude[:, None], -torch.inf).amax(-1).permute(2, 0, 1)
        dist = 1 - torch.cat((res[:2], full[None], res[2:]), 0)
        return dist[:3], dist.amax(-1), nearest.short()


def bank(x):
    refs = F.normalize(torch.stack(x).float(), dim=-1)
    return refs.permute(1, 0, 2, 3).reshape(-1, refs.shape[-1]).contiguous()


def compute(p, engine, inputs, frozen, model, side, places, pilot):
    rows, h, g, refs = groups(p)
    depths = DEPTHS[model]
    if model == "DINO2":
        data = dino(inputs[p], "half", side)
        old = data[:, [TAPS.index(k) for k in depths]]
        prev = None
    else:
        data, nearest, _ = load(inputs[side], p)
        old = data[:, [LAYERS.index(k) for k in depths]]
        prev = nearest[:, [LAYERS.index(k) for k in depths]]

    def encode(row):
        im = load_rgb(row)
        if model == "DINO2":
            taps = engine.features(im, side, depths)
            return [taps[k] for k in depths]
        state = frozen.begin(im)
        return [frozen.advance(state, k).raster() for k in depths]

    keys = [bank(tensors) for tensors in zip(*(encode(r) for r in refs), strict=True)]
    records = []
    maps = []
    sources = []
    order = (rows + h)[:2] if pilot else (rows + h)
    for i, row in enumerate(order):
        expired()
        answers = [places.evaluate(k, q) for k, q in zip(keys, encode(row), strict=True)]
        z, x, y = (torch.stack(v).cpu().numpy() for v in zip(*answers, strict=True))
        np.testing.assert_array_equal(z, old[i])
        if prev is not None:
            np.testing.assert_array_equal(y, prev[i])
        assert np.isfinite(x).all() and np.all(x[:, 1] >= x[:, 3]) and np.all(x >= x[:, 2:3])
        records.append(
            dict(product=p, side=side, id=row["id"], hash=sha(x.tobytes()), nearest=sha(y.tobytes()))
        )
        maps.append(x)
        sources.append(y)
        if i % 100 == 0:
            print(model, p, side, i, len(order), flush=True)
    np.save(OUT / f"{p}.{side}.npy", np.stack(maps))
    np.save(OUT / f"{p}.{side}.nearest.npy", np.stack(sources))
    return records


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=DEPTHS)
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    model = args.model
    source, base, *jobs = parents()
    if model == "DINO2":
        inputs = read(base)["index"]
        engine = Small(read(source)["asset"], torch.float16)
    else:
        inputs = {read(v)["side"]: v for v in jobs[:2]}
        assert all(read(v)["size"] == model and not read(v)["pilot"] for v in inputs.values())
        engine = VisualOnly(source, model)
    checks = []
    profile = {}
    for side in SIDES:
        frozen = None if model == "DINO2" else Layout(engine, side)
        layouts = Positions(side, "cuda")
        profile[side] = layouts.profile
        for p in (P[:1] if args.pilot else P):
            checks.extend(compute(p, engine, inputs, frozen, model, side, layouts, args.pilot))
    table("checks.csv", checks)
    save("design.json", dict(inputs=inputs, model=model, depths=DEPTHS[model], seeds=SEEDS, profile=profile))
    save(
        "summary.json",
        dict(
            model=model,
            n=len(checks),
            pilot=args.pilot,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            audit="Identical three nested supports at every reference patch distance after max retrieval.",
        ),
    )


if __name__ == "__main__":
    main()
