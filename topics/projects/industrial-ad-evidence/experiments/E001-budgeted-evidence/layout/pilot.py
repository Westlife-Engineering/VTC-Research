"""C01. Separate length, layout and contents, one object at a time.

The offline donor permutation cycles within product × original size × split.
The fixed normal dictionary and preprocessing are identical across queried objects.
"""
import argparse
import json
import time
import numpy as np
import torch
from torch.nn.functional import normalize

from common import OUT, PRODUCTS, EXPAND, expired, paired, product_rows, save, sha
from engine import Engine, tensor_hash
from roles.data import load_rgb


def uniform(k, device):
    h, w = {72: (4, 2), 192: (3, 1), 576: (1, 1)}[k]
    groups = torch.arange(576, device=device).reshape(24//h, h, 24//w, w)
    groups = groups.permute(0, 2, 1, 3).reshape(k, h * w)
    return groups[:, h//2*w+w//2], groups


def map_score(feats, bank, radius):
    ids = torch.arange(576, device=feats.device)
    coords = torch.stack([ids // 24, ids % 24], -1)
    far = (coords[:, None] - coords).abs().amax(-1) > radius
    score = (normalize(feats.float(), dim=-1) @ bank.T).view(576, -1, 576).amax(1)
    return 1 - score.masked_fill(far, -torch.inf).amax(-1)


def stats(d, ix):
    selected = d[ix]
    grid = torch.zeros(24, 24, device=d.device)
    grid.view(-1)[ix] = 1
    touch = ((grid[1:] * grid[:-1]).sum() + (grid[:, 1:] * grid[:, :-1]).sum()) / len(ix)
    bins = grid.reshape(6, 4, 6, 4).sum((1, 3))
    return dict(peak=float(d.topk(2).values.mean()), mass=float(selected.mean()),
                compact=float(touch), density=float(bins.max()), outer=float(1 - grid[3:-3, 3:-3].sum()/len(ix)))


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("product", choices=PRODUCTS+EXPAND)
    ap.add_argument("--source", choices=("m", "b16"), default="b16")
    args = ap.parse_args()
    splits = product_rows(args.product, "manifest" if args.product in PRODUCTS else "extension", seed="C01/42")
    engine = Engine()
    refs = [engine.prepare(load_rgb(r), taps=(16,)) for r in splits["ref"]]
    def fields(p):
        return {"m": p["visual"], "b16": p["blocks"][16].float().mean(1)}
    bank = {key: normalize(torch.cat([fields(p)[key] for p in refs]).float(), dim=-1) for key in fields(refs[0])}
    fixed = refs[0]["visual"]
    ctrl = {}
    for k in (72, 192, 576):
        ix, _ = uniform(k, engine.device)
        ctrl[k] = dict(vector=tensor_hash(fixed[ix]), **engine.read(refs[0], fixed[ix], ix, trace=True))
    meta = dict(arms=vars(args), reference_ids=[r["id"] for r in splits["ref"]], fixed=ctrl,
                selection="nearest normal cosine in 3x3; top-k stable then raster", seed="C01/42",
                text=refs[0]["text"], n=576, side=672, donor="previous SHA-sorted query, circular by role")
    save("protocol.json", meta)
    records = []
    def score(info, donor):
        row, p, maps, ix_by_k = info
        assert row["id"] != donor[0] and row["role"] == donor[1]
        z = p["visual"]
        assert torch.equal(p["before"], refs[0]["before"]) and torch.equal(p["after"], refs[0]["after"])
        assert torch.equal(p["pos"], refs[0]["pos"]) and torch.equal(p["mask"], refs[0]["mask"])
        results = {"full": engine.read(p)}
        direct = {}
        for k, pick in ix_by_k.items():
            u, groups = uniform(k, engine.device)
            alt = donor[2][k]
            for key, d in maps.items():
                idx = torch.argsort(d, descending=True, stable=True)[:k].sort().values
                direct[key + str(k)] = stats(d, idx)
            direct["capture" + str(k)] = float(torch.isin(pick, u).float().mean())
            def add(name, rows, coords):
                results[f"{name}{k}"] = engine.read(p, rows, coords)
            add("uniform", z[u], u)
            add("mean", z[groups].float().mean(1).half(), u)
            add("top", z[pick], pick)
            add("mis", z[pick], alt)
            add("reset", z[pick], u)
            add("fixed", fixed[u], pick)
            # Same role permutation for the fixed-vector null is an exact reindexing.
        return dict(id=row["id"], role=row["role"], product=row["product"], width=row["width"],
                    height=row["height"], donor=donor[0], direct=direct, results=results,
                    indices={k: ix.tolist() for k, ix in ix_by_k.items()},
                    maps={key: d.tolist() for key, d in maps.items()})

    start = time.perf_counter()
    with (OUT / "predictions.jsonl").open("x") as f:
        for role in ("fit", "dev"):
            samples = splits[role]
            assert len(set((x["width"], x["height"]) for x in samples)) == 1
            first = prev = None
            def append(item, donor):
                rec = score(item, donor)
                records.append(rec)
                f.write(json.dumps(rec, allow_nan=False) + "\n")
                f.flush()
                if len(records) % 10 == 1:
                    print(len(records), role, time.perf_counter()-start)
            for row in samples:
                expired()
                p = engine.prepare(load_rgb(row), taps=(16,))
                maps = {key: map_score(x, bank[key], 1) for key, x in fields(p).items()}
                assert all(torch.isfinite(x).all() for x in maps.values())
                rank = torch.argsort(maps[args.source], descending=True, stable=True)
                ix = {k: rank[:k].sort().values for k in (72, 192)}
                item = (row, p, maps, ix)
                if first is None:
                    first = item
                else:
                    append(item, prev)
                prev = (row["id"], role, ix)
            append(first, prev)
            paired(records[-len(samples):], samples[1:] + samples[:1])
    assert sorted(r["donor"] for r in records) == sorted(r["id"] for r in records)
    save("summary.json", dict(product=args.product, selection=args.source, n=len(records),
                              arms=list(records[0]["results"]), fixed=ctrl,
                              peak_mib=torch.cuda.max_memory_allocated()/2**20,
                              elapsed_s=time.perf_counter()-start))


if __name__ == "__main__":
    main()
