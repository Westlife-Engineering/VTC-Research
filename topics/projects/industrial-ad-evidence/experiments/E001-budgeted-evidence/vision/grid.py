"""E01: layer and resolution factorial. No masks, labels or holdout at inference.

Rows are *measured* B1 full forwards with shared taps. Truncation costs require
separate prefix execution. Refs are fixed, ordered by their audited pool ranks.
"""
import argparse
import json
import time
import numpy as np
import torch
from torch.nn.functional import normalize
from common import ROOT, PRODUCTS, EXPAND, OUT, expired, product_rows, save, paired
from engine import Engine
from roles.data import load_rgb


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def normal_scores(x, bank, far):
    """Per-reference nearest cosines. One map for every matching constraint."""
    if x.ndim == 2:
        x = x[:, None, :]
        bank = bank[:, :, None, :]
    n, q, dim = x.shape
    b = len(bank)
    z = normalize(x.reshape(-1, dim).float(), dim=-1)
    # Divide large patch grids to keep temporary memory bounded.
    result = []
    for ref in bank:
        r = normalize(ref.reshape(-1, dim).float(), dim=-1)
        sim = (z @ r.T).view(n, q, n, q).amax(-1)
        same = sim.diagonal(dim1=0, dim2=2).T
        any_loc = sim.amax(2)
        local = sim.masked_fill_(far[:, None, :], -torch.inf).amax(2)
        result.append(torch.stack([same, local, any_loc], 0))
    dist = 1 - torch.stack(result, 0)
    assert dist.shape == (b, 3, n, q)
    return dist


def get_maps(features, bank, far):
    all_maps = {}
    for key in features:
        x = features[key]
        ref = bank[key]
        variants = [(key, x, ref)] if x.ndim == 2 else [
            (key+"p", x, ref), (key+"c", x.float().mean(1), ref.float().mean(2))]
        for name, current, memory in variants:
            d = normal_scores(current, memory, far)
            best = d.amin(0)
            for i, region in enumerate(("exact", "near", "any")):
                all_maps[f"{name}.{region}"] = best[i].amax(-1)
            if current.ndim == 3:
                all_maps[name+".avg"] = best[1].mean(-1)
            all_maps[name+".one"] = d[0, 1].amax(-1)
            all_maps[name+".consensus"] = d[:, 1].mean(0).amax(-1)
    maps = torch.stack(list(all_maps.values())).cpu().numpy()
    if not np.isfinite(maps).all():
        raise ValueError("Nonfinite map")
    return list(all_maps), maps


def fields(p):
    return {**{f"b{i}":x for i,x in p["blocks"].items()}, "m":p["visual"]}


def neighbors(side, device):
    g = side//28
    ix = torch.arange(g*g, device=device)
    pos = torch.stack([ix//g, ix%g], dim=-1)
    return (pos[None] - pos[:, None]).abs().amax(-1) > 1


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("product", choices=PRODUCTS+EXPAND)
    ap.add_argument("side", type=int)
    ap.add_argument("--layers", nargs="+", type=int, default=[4, 8, 12, 16, 20, 24, 28, 32])
    ap.add_argument("--lm", action="store_true", help="add unpruned fixed-scale first score")
    a = ap.parse_args()
    splits = product_rows(a.product, "manifest" if a.product in PRODUCTS else "extension")
    ref = splits["ref"]
    query = splits["fit"] + splits["dev"]
    save("selection.json", dict(settings=vars(a), ids={k:[r["id"] for r in v] for k,v in splits.items()}))
    engine = Engine()
    far = neighbors(a.side, engine.device)
    def encode(row):
        im = load_rgb(row)
        return engine.prepare(im, a.side, a.layers)
    refs = [fields(encode(r)) for r in ref]
    bank = {k: torch.stack([r[k] for r in refs]) for k in refs[0]}
    del refs
    start = sync()
    recs, maps = [], []
    with (OUT / "predictions.jsonl").open("x") as f:
        for j, row in enumerate(query):
            expired()
            t0 = sync()
            p = encode(row)
            t1 = sync()
            names, x = get_maps(fields(p), bank, far)
            t2 = sync()
            lm = engine.read(p) if a.lm else None
            t3 = sync()
            del p
            if j == 0:
                channels = names
                save("channels.json", channels)
            assert names == channels and x.shape == (len(names), (a.side//28)**2)
            maps.append(x)
            rec = dict(id=row["id"], role=row["role"], product=row["product"], side=a.side,
                       n=(a.side//28)**2, lm=lm, encode_s=t1-t0, all_maps_s=t2-t1, lm_s=t3-t2)
            recs.append(rec)
            f.write(json.dumps(rec, allow_nan=False) + "\n")
            f.flush()
            if j%10 == 0:
                print(j+1, len(query), t3-start, "peak MiB", torch.cuda.max_memory_allocated()/2**20)
    paired(recs, query)
    np.save(OUT / "distances.npy", np.stack(maps), allow_pickle=False)
    save("summary.json", dict(config=vars(a), n=len(query), fit=len(splits["fit"]), channels=len(channels),
                              shape=list(np.stack(maps).shape), elapsed_s=sync()-start,
                              peak_mib=torch.cuda.max_memory_allocated()/2**20,
                              mean_ms={k:1000*float(np.mean([v[k] for v in recs])) for k in
                                       ("encode_s", "all_maps_s", "lm_s")}))


if __name__ == "__main__":
    main()
