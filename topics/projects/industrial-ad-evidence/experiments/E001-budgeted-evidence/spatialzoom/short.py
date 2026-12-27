"""DINO13. True short sequence with absolute DINO positions and three banks."""

import argparse
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT, expired, parent_file, save, sha
from contrast.score import P
from phasegrid.score import split
from roles.data import load_rgb
from scorecard import parents, read, table
from smalltower.encoder import Small
from spatialzoom.regions import proposals, keep, specs, auxiliary, CONTEXT_POLICIES
from spatialzoom.diagnose import data

BANKS = ("complete", "subset", "short")
SETS = {
    0: ("mix98", "area196", "mix196", "spread196", "mixdonor196"),
    1: ("mix392", "area392", "spread392", "center392", "mixdonor392"),
}


CONTEXT = {
    0: tuple(k + "196sample" for k in CONTEXT_POLICIES) + ("mix343", "mixdonor343", "area343"),
    1: tuple(k + "196pool" for k in CONTEXT_POLICIES) + ("spread343", "center343"),
}


def pack(x):
    # x: references, patches in original raster order, channels.
    return F.normalize(x.float().reshape(-1, 384), dim=-1).contiguous()


def distance(x, bank):
    return 1 - (pack(x) @ bank.T).amax(1)


def project(net, row):
    return net.network.embeddings(net.pixels(load_rgb(row), 784))


def encode(net, embed, index=None, context=None):
    if index is None:
        x = embed
    else:
        x = torch.cat((embed[:, :1], embed[:, 1:].index_select(1, index)), 1)
    length = x.shape[1]
    if context is not None:
        outer = embed[:, 1:].index_select(1, context.flatten()).view(1, *context.shape, 384)
        z = outer[:, :, 0] if outer.shape[2] == 1 else outer.float().mean(2).to(embed.dtype)
        x = torch.cat((x, z), 1)
        assert x.shape[1] == 1373
    for layer in net.network.encoder.layer:
        x = layer(x)[0]
    return net.network.layernorm(x)[0, 1:length]


def rows_for(priority, key):
    policy, n, _ = specs()[key]
    same = policy.removesuffix("donor") if policy == "mixdonor" else policy
    mask = keep(priority[same], n)
    return np.where(mask)[1].reshape(len(mask), 4 * n)


def libraries(net, refs, paths):
    rgb = [load_rgb(r) for r in refs]
    low = torch.stack([net.features(im, 280, (12,))[12] for im in rgb])
    ranking = []
    for j in range(8):
        pool = torch.cat([low[:j], low[j + 1 :]], dim=0)
        scores = distance(low[j], pack(pool)).view(1, 100, 4)
        ranking.append(split(scores.cpu().numpy(), 280)[0])
    ranking = np.stack(ranking)
    choice = proposals(ranking, refs)
    vectors = [project(net, r) for r in refs]
    full = torch.stack([encode(net, v) for v in vectors])
    fullbank = pack(full)
    matrices = {}
    indices = {}
    for key in paths:
        ids = rows_for(choice, key)
        ix = torch.as_tensor(ids, device=full.device)
        sub = torch.stack([z.index_select(0, i) for z, i in zip(full, ix, strict=True)])
        ctx = auxiliary(ids, specs()[key][2])
        extra = [None] * len(ids) if ctx is None else torch.as_tensor(ctx, device=full.device)
        short = torch.stack([encode(net, v, i, c) for v, i, c in zip(vectors, ix, extra, strict=True)])
        matrices[key] = (fullbank, pack(sub), pack(short))
        indices[key] = ids.astype(np.int16)
    return matrices, indices


def input_indices(job, p, rows, h, paths, low):
    cfg = read(job, p + ".json")
    assert cfg["ids"] == [r["id"] for r in rows + h]
    priority = proposals(low, rows + h)
    ids = {}
    with np.load(parent_file(job, p + ".npz"), allow_pickle=False) as archive:
        for key in paths:
            policy, n, _ = specs()[key]
            order = priority[policy]
            np.testing.assert_array_equal(order, archive["order." + policy])
            ids[key] = np.where(keep(order, n))[1].reshape(len(order), n * 4)
    return ids


def collect(net, p, paths, job, pilot, verify):
    base = read(job)
    rows, h, g, tiny, bank, (low, high) = data(base["curve"], base["read9"], p)
    from evidence.verify import groups

    refs = groups(p)[3]
    matrices, indices = libraries(net, refs, paths)
    ix = input_indices(job, p, rows, h, paths, low)
    samples = (rows + h)[:3] if pilot else (rows + h)
    count = len(samples)
    index = {k: torch.as_tensor(v[:count], device="cuda") for k, v in ix.items()}
    context = {}
    for k in paths:
        ctx = auxiliary(ix[k][:count], specs()[k][2])
        context[k] = [None] * count if ctx is None else torch.as_tensor(ctx, device="cuda")
    values = {k: np.empty((count, len(BANKS), v.shape[1]), np.float32) for k, v in index.items()}
    log = []
    ncheck = 0
    full_ix = torch.arange(3136, device="cuda")
    for i, row in enumerate(samples):
        expired()
        emb = project(net, row)
        if verify or i == 0:
            dense = encode(net, emb, full_ix)
            s = distance(dense, matrices[paths[0]][0]).cpu().numpy()
            np.testing.assert_array_equal(s, high[i])
            ncheck += 1
        score = []
        for key in paths:
            q = encode(net, emb, index[key][i], context[key][i])
            score.append(torch.stack([distance(q, b) for b in matrices[key]]))
        for k, z in zip(paths, score, strict=True):
            v = z.cpu().numpy()
            assert np.isfinite(v).all() and np.all(v[0] <= v[1] + 2.0e-6)
            values[k][i] = v
            log.append(dict(product=p, id=row["id"], arm=k, sha=sha(v.tobytes())))
        if i % 60 == 0:
            print(p, i, count, paths, flush=True)
    out = {}
    for k in paths:
        out[k + ".scores"] = values[k]
        out[k + ".ix"] = ix[k][:count].astype(np.int16)
        out[k + ".ref"] = indices[k]
    np.savez_compressed(OUT / (p + ".npz"), **out)
    return log, ncheck


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shard", type=int, choices=SETS)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--context", action="store_true")
    a = ap.parse_args()
    job, dino = parents()[:2]
    net = Small(read(dino)["asset"], torch.float16)
    paths = SETS[a.shard] if not a.pilot else ("mix98", "mix196", "mix392", "mixdonor196")
    if a.context:
        paths = CONTEXT[a.shard] if not a.pilot else ("mix196sample", "area196pool", "mix343")
    hist = []
    n = 0
    for p in (P[:1] if a.pilot else P):
        events, tests = collect(net, p, paths, job, a.pilot, a.shard == 0)
        hist.extend(events)
        n += tests
    table("checks.csv", hist)
    save(
        "summary.json",
        dict(
            geometry=job,
            source=dino,
            shard=a.shard,
            arms=paths,
            banks=BANKS,
            pilot=a.pilot,
            context=a.context,
            full_count=n,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            queries=len(hist) // len(paths),
            state="Dense patch embedding, add class and true full positional interpolation, gather patches before first block.",
            gallery="Selected by each reference querying the other seven 280px complete references. All selected keys global.",
        ),
    )


if __name__ == "__main__":
    main()
