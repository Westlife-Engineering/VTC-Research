"""G8. Paired directional distances only. No generation, labels or updated model weights.

Each 24x24 grid cell has four 14px sub-blocks. f and b denote query-to-support
and support-to-query. The transpose of ONE cosine matrix supplies b. Local
and unrestricted matching pick their own worst sub-block. g instead queries
the entire support with the sub-block that was worst in local matching.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch
import torch.nn.functional as F

from .cohort import Sample, view_key
from .config import EXP, digest, run_dir
from .features import TAPS
from .runlog import Ledger, progress, stage, tensor_digest, write_json
from .signals import near_mask, random_control, top5_neighbors, topk_stable

LAYERS = (16, 24)
SUPPORTS = ("R1", "R2")
MANIFEST = "b6bcb14f8cca54be59ebecdb64ce914bf377cbe2de8ae68b2a25d7ad5f10283e"
PARENTS = {
    "R1": ("direct", "a10a15ef370b87634fb7773a8a0eea8fe63734122aaeb196b20d86698d1503a9"),
    "R2": ("direct2", "77d9dc6f4a2994d182ddc71a978a776fd817664e7d9abc79a5f952d8afe13ce1"),
}
MODES = ("local", "reverse", "project", "random", "g", "global", "back", "both")
RULES = dict(schema="e002-G8-v1", taps=list(LAYERS), grid=[24, 24], reach=1, dtype="float32",
             match="cosine max across allowed cells and sub-blocks, then maximum of four distances",
             reverse="transpose", g="global nearest of local worst, via parent top5 routine",
             ties="smallest raster cell, then smallest sub-block",
             routes=list(MODES), keep=24, split=12, random="42/e002-control/reverse-tail",
             projection="source order by descending b_local. Skip duplicate destinations and core cells")
FILES = ("pilot.json", "e002/inc_reverse.py", "e002/config.py", "e002/cohort.py", "e002/features.py",
         "e002/signals.py", "e002/qwen.py", "e002/images.py", "e002/runlog.py")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def same(a, b, name):
    require(a.shape == b.shape and a.dtype == b.dtype and tensor_digest(a) == tensor_digest(b),
            f"not bitwise identical: {name}")


def match(matrix, near=None):
    """[4N,4N] cosine -> distances and destinations, with all four sub-blocks for CPU verification."""
    n = matrix.shape[0] // 4
    require(matrix.shape == (4*n, 4*n) and matrix.dtype == torch.float32, "cosine matrix")
    sim = matrix.reshape(n, 4, n, 4)
    if near is not None:
        require(near.shape == (n, n) and near.dtype == torch.bool, "neighborhood")
        sim = sim.masked_fill(~near[:, None, :, None], -torch.inf)
    per_sub = 1 - sim.amax((2, 3))
    pos = sim.reshape(n, 4, n*4).argmax(-1)
    worst = per_sub.argmax(-1)
    best = pos.gather(1, worst[:, None]).flatten()
    return dict(dev=per_sub.amax(-1), worst=worst, match_cell=best // 4, match_sub=best % 4,
                distances=per_sub, positions=pos)


def compute(q, r, hw=(24, 24)):
    n = hw[0]*hw[1]
    require(q.shape == r.shape and q.ndim == 3 and q.shape[:2] == (n, 4), "input shape")
    near = near_mask(hw).to(q.device)
    unit = lambda x: F.normalize(x.float().flatten(0, 1), dim=-1)
    sim = unit(q) @ unit(r).T
    maps = {}
    for tag, matrix in (("f", sim), ("b", sim.T)):
        maps[tag+"_local"] = match(matrix, near)
        maps[tag+"_global"] = match(matrix)
    pos, cos = top5_neighbors(q, r, maps["f_local"]["worst"])
    maps["g"] = 1 - cos[:, 0]
    return maps, pos, cos


def validate_layer(layer, hw=(24, 24)):
    """Reconstruct the per-cell summaries and enforce both distance inequalities."""
    n = hw[0]*hw[1]
    ids = torch.arange(n)
    check = {"g"}
    for tag in ("f", "b"):
        for domain in ("local", "global"):
            name = tag+"_"+domain
            check.add(name)
            m = layer[name]
            require(set(m) == {"dev", "worst", "match_cell", "match_sub", "positions", "distances"}, "keys")
            for k, x in m.items():
                require(x.shape == ((n, 4) if k in ("positions", "distances") else (n,)), k+" shape")
                if k in ("dev", "distances"):
                    require(x.dtype == torch.float32 and bool(((x >= -1e-5) & (x <= 2.00001)).all()), k+" range")
                else:
                    require(x.dtype == torch.int64, k+" dtype")
            d, p = m["distances"], m["positions"]
            require(bool(((p >= 0) & (p < n*4)).all()), "match out of grid")
            if domain == "local":
                a, b = p//4, ids[:, None]
                require(bool((((a//hw[1] - b//hw[1]).abs() <= 1) &
                              ((a % hw[1] - b % hw[1]).abs() <= 1)).all()), "nonlocal winner")
            w = d.argmax(-1)
            z = p[ids, w]
            same(m["dev"], d[ids, w], "worst value")
            same(m["worst"], w, "worst index")
            same(m["match_cell"], z//4, "match cell")
            same(m["match_sub"], z % 4, "match sub-block")
        require(bool((layer[tag+"_global"]["distances"] <= layer[tag+"_local"]["distances"]).all()),
                "global minimum exceeds restricted minimum")
    # A->B's chosen target in B can always match back to A, or do better.
    # This is a per-sub-block cross-check of the transpose in both domains.
    for domain in ("local", "global"):
        for a,b in (("f","b"),("b","f")):
            m = layer[a+"_"+domain]
            other = layer[b+"_"+domain]["distances"].flatten()
            require(bool((other[m["positions"]] <= m["distances"]).all()), "inconsistent transpose")
    g = layer["g"]
    require(set(layer) == check and g.shape == (n,) and g.dtype == torch.float32, "incomplete maps")
    # Parent top5 uses a second, smaller GEMM. Keep its exact value but check against the full matrix.
    direct = layer["f_global"]["distances"][ids, layer["f_local"]["worst"]]
    require(bool((abs(g-direct) <= 1e-5).all()), "g differs from global distance of local worst")


def order(record, mode, seed):
    """Return ordered *query* cells and the distance contributed by each source (for diagnostics)."""
    prefix, tap = mode[:-2], mode[-2:]
    require(prefix in MODES and tap in ("16", "24"), "unknown route "+mode)
    layer = record["h"+tap]
    domain = "global" if prefix in ("both", "global", "back") else "local"
    f = layer["f_"+domain]["dev"]
    b = layer["b_"+domain]
    if prefix in ("g", "local", "global", "back"):
        score = layer["g"] if prefix == "g" else b["dev"] if prefix == "back" else f
        cells = topk_stable(score, 24)
        return cells, score[cells].tolist()
    cells = topk_stable(f, 12)
    values = f[cells].tolist()
    if prefix == "random":
        tail = random_control(seed, "reverse-tail", len(f), cells, 12)
        return cells+tail, values+f[tail].tolist()
    for i in topk_stable(b["dev"], len(f)):
        dest = int(b["match_cell"][i]) if prefix == "project" else i
        if dest not in cells:
            cells.append(dest)
            values.append(float(b["dev"][i]))
            if len(cells) == 24:
                return cells, values
    raise ValueError("not enough distinct projected destinations")


def select(record, mode, seed):
    """Stable sorted original query coordinates, for native routing."""
    return sorted(order(record, mode, seed)[0])


def path_for(source, view, support):
    require(support in SUPPORTS, "support")
    return Path(source).parent/"reverse"/support/(view_key(view)+".pt")


@lru_cache(maxsize=2)
def parent_index(source, support):
    name, sha = PARENTS[support]
    path = source.parent/"summary"/name/"audit.json"
    require(digest(path) == sha and digest(source/"data/MANIFEST.sha256") == MANIFEST, "parent index or manifest")
    d = read(path)
    require(d["support"] == support and d["source"] == str(source) and d["manifest"] == MANIFEST, "parent run")
    return d["hashes"]


def old_record(source, item, support, refid, cache):
    parent = cache/("features" if support == "R1" else "features-r2")/"qwen"/(view_key(item["view_id"])+".pt")
    sha = parent_index(source, support)[str(parent)]
    require(digest(parent) == sha, "old feature checksum")
    old = torch.load(parent, map_location="cpu", weights_only=True)
    require((old["manifest"], old["image"], old["support"], old["support_view_id"], old["view_id"], tuple(old["taps"]))
            == (MANIFEST, item["image_sha256"], support, refid, item["view_id"], TAPS), "wrong parent feature")
    identity = dict(schema=RULES["schema"], worker=digest(__file__), manifest=MANIFEST, support=support,
                    view_id=item["view_id"], support_view_id=refid, image=item["image_sha256"],
                    parent=str(parent), parent_sha256=sha, pixels_sha256=old["pixels_sha256"],
                    ref_z=old["ref_z"], z=tensor_digest(old["z"]))
    return old, identity


def verify_parent(layer, old, depth, pos=None, cos=None):
    i = TAPS.index(depth)
    for k in ("dev", "match_cell", "match_sub"):
        same(layer["f_local"][k], old[k][i], k)
    if pos is not None:
        same(cos, old["top5_cos"][i], "top5_cos")
        same(pos, old["top5_pos"][i], "top5_pos")
    same(layer["g"], 1 - old["top5_cos"][i, :, 0], "g")


def content_hash(data):
    """Canonical typed hash independent of torch.save's archive metadata."""
    def key(x):
        if torch.is_tensor(x):
            return [str(x.dtype), list(x.shape), tensor_digest(x)]
        if isinstance(x, dict):
            return {k:key(v) for k,v in x.items()}
        return x
    return hashlib.sha256(json.dumps(key(data), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def save_checked(path, data):
    """Never replace a published record. A retry recomputes and compares even after an interrupted shard."""
    sha = content_hash(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as stream:
            tmp = Path(stream.name)
        try:
            torch.save(dict(data, content_sha256=sha), tmp)
            try:
                os.link(tmp, path)
            except FileExistsError:
                pass
        finally:
            tmp.unlink(missing_ok=True)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    require(saved.pop("content_sha256") == sha == content_hash(saved), "conflicting reverse cache")
    return sha


def load_record(source, item, support, refid, cache):
    source = Path(source).resolve()
    old, identity = old_record(source, item, support, refid, Path(cache).resolve())
    path = path_for(source, item["view_id"], support)
    data = torch.load(path, map_location="cpu", weights_only=True)
    sha = data.pop("content_sha256")
    require(set(data) == {"identity", "h16", "h24"} and data["identity"] == identity and
            content_hash(data) == sha, "reverse feature identity")
    for depth in LAYERS:
        layer = data["h"+str(depth)]
        validate_layer(layer)
        verify_parent(layer, old, depth)
    return dict(data, content_sha256=sha)


def metadata(source, cache, split):
    return dict(source=str(source), cache=str(cache), manifest=MANIFEST, pairs_sha=digest(split),
                files={k:digest(EXP/k) for k in FILES}, rules=RULES, parents={s:v[1] for s,v in PARENTS.items()})


@torch.no_grad()
def run(args):
    from .images import load
    from .qwen import QwenHost

    root, source, cache = run_dir(), args.source.resolve(strict=True), args.cache.resolve(strict=True)
    top = source.parent
    require(source == top/"dataset" and cache == top/"cache" and root.parent.parent == top/"work"
            and args.pairs.resolve() == root/"pairs.json" and not (top/"reverse").is_symlink(), "wrong run root")
    require(digest(source/"data/MANIFEST.sha256") == MANIFEST, "not locked X")
    sample = Sample(source)
    ids = read(args.pairs)
    pairs = {p["pair_id"]:p for p in sample.pairs}
    require(ids and len(ids) == len(set(ids)) and set(ids) <= pairs.keys(), "pair shard")
    meta = metadata(source, cache, args.pairs)
    proof = root/"provenance/reverse.json"
    if proof.exists():
        require(read(proof) == meta, "cannot restart with different rules")
    else:
        write_json(proof, meta)
    fingerprint = digest(proof)
    ledger = Ledger("inc-reverse", run=root, extra=dict(fingerprint=fingerprint))
    index = root/"acceptance/reverse.json"
    entries = []
    with stage(ledger, pairs=len(ids)):
        host = QwenHost()
        for i, pid in enumerate(ids, 1):
            pair = pairs[pid]
            refs = {}
            for support in SUPPORTS:
                refid = pair["support"][support]
                refs[support] = host.features(*load(sample.support_image(refid), host.device), taps=LAYERS)
                ledger.add(ref_vision=1)
            for side, item in sample.sides(pair):
                px, grid = load(sample.data/item["image"], host.device)
                query = host.features(px, grid, taps=LAYERS)
                ledger.add(query_vision=1)
                for support, ref in refs.items():
                    old, identity = old_record(source, item, support, pair["support"][support], cache)
                    require(identity["pixels_sha256"] == tensor_digest(px) and identity["ref_z"] == tensor_digest(ref["z"]),
                            "pixel or reference mismatch")
                    same(query["z"], old["z"], "query merger")
                    data = {"identity":identity}
                    for depth in LAYERS:
                        h = f"h{depth}"
                        maps, pos, cos = compute(query[h], ref[h])
                        data[h] = {k:({n:t.cpu() for n,t in v.items()} if isinstance(v, dict) else v.cpu())
                                   for k,v in maps.items()}
                        validate_layer(data[h])
                        verify_parent(data[h], old, depth, pos, cos)
                    path = path_for(source, item["view_id"], support)
                    require(path.resolve() == path, "unsafe destination")
                    reused = path.exists()
                    sha = save_checked(path, data)
                    entries.append(dict(pair_id=pid, side=side, identity=identity, content_sha256=sha,
                                        path=str(path), sha256=digest(path)))
                    ledger.add(records=1, rechecked=int(reused))
            progress(f"{i}/{len(ids)} {pid} {len(entries)} verified reverse records", run=root)
        require(len(entries) == 4*len(ids), "missing cache entries")
        write_json(index, dict(fingerprint=fingerprint, entries=entries,
                               bitwise=["z", "ref_z", "pixels_sha256", "dev", "match_cell", "match_sub",
                                        "top5_cos", "top5_pos"]))
        ledger.notes(index_sha256=digest(index), entries=len(entries))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "pairs", "cache"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(parser.parse_args())
