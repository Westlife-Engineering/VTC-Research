"""J3, R1 only. First letter selects the reference, second the inspected image.

AD runs both full towers including comparison, then omits comparison rows at
the LLM boundary. All row values are native to each model. The only shared
feature is the Qwen physical selection obtained from the accepted R1 cache.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path

import torch

from .cohort import Sample, view_key
from .config import AD_DIR, EXP, digest, load_pilot, run_dir
from .extract import TAPS
from .images import load
from .inc_ablate import packed_input
from .inc_native import identity
from .inc_relay import selected
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json
from .signals import pool_reference, topk_stable

ARMS = ("SS", "SW", "WS", "WW", "SS-roll", "WW-roll")
H24, GLOBAL = "ad-h24-nocmp", "ad-global-nocmp"
P = "178b9b970484a7ab4590f8ecea96302b70fbd397f8d339aacff3e853c8aec236"
X = "b6bcb14f8cca54be59ebecdb64ce914bf377cbe2de8ae68b2a25d7ad5f10283e"
CACHE_AUDIT = {P: "1566c670496715bc1e568621162caabc6969db24fd72362aab0bdaafb7d2b369",
               X: "a10a15ef370b87634fb7773a8a0eea8fe63734122aaeb196b20d86698d1503a9"}
R_NAME = "20261229T054014Z-gpu41-6d7a3d3576cb4642bec5374f509222da"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def arguments(check=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--model", choices=("ad", "qwen"), required=True)
    if check:
        p.add_argument("--runs", type=Path, nargs="+", required=True)
        p.add_argument("--out", type=Path, required=True)
    return p.parse_args()


def arms(model, manifest):
    require(manifest in CACHE_AUDIT and model in ("ad", "qwen"), "unknown cohort or model")
    return ARMS if model == "qwen" else ARMS + ((H24, GLOBAL) if manifest == P else (GLOBAL,))


def owner(sample):
    return sample.run.parent/R_NAME if sample.manifest_sha256 == P else sample.run.parent


@lru_cache(maxsize=2)
def hashes(root, manifest):
    audit = root/"summary/direct/audit.json"
    require(digest(audit) == CACHE_AUDIT[manifest], "unverified Qwen cache index")
    return json.loads(audit.read_bytes())["hashes"]


def cache(sample, refid, item):
    manifest = sample.manifest_sha256
    src = sample.run if manifest == P else owner(sample)/"cache"
    path = src/"features/qwen"/(view_key(item["view_id"])+".pt")
    sha = digest(path)
    require(sha == hashes(owner(sample), manifest)[str(path)], "changed Qwen cache")
    f = torch.load(path, weights_only=True, map_location="cpu")
    require((f["view_id"], f["support_view_id"], f["support"], tuple(f["taps"])) ==
            (item["view_id"], refid, "R1", TAPS) and f["dev"].shape == (len(TAPS), 576)
            and f["z"].shape == (576, 3584) and f["z"].dtype == torch.bfloat16, "cache identity")
    if manifest == X:
        require(f["manifest"] == manifest and f["image"] == item["image_sha256"], "X cache input")
    return f, dict(source=str(path), source_hash=sha, support="R1", support_view_id=refid)


def geometry(scores):
    order = topk_stable(scores, 24)
    y, x = divmod(order[0], 24)
    near = sorted(set(range(576))-set(order[:8]),
                  key=lambda i: ((i//24-y)**2 + (i%24-x)**2, i))
    cells = {"S": sorted(order), "W": sorted(order[:8]+near[:16])}
    used = set(cells["S"] + cells["W"])
    groups, anchors = [], []
    for band in range(8):
        free = [72*band+24*r+c for c in range(24) for r in range(3)
                if 72*band+24*r+c not in used]
        # Balanced contiguous segments. Assign remainders left to right.
        size, rem = divmod(len(free), 5)
        start = 0
        for j in range(5):
            stop = start + size + int(j < rem)
            g = free[start:stop]
            sy, sx = sum(i//24 for i in g), sum(i%24 for i in g)
            anchor = min(g, key=lambda i: ((len(g)*(i//24)-sy)**2+(len(g)*(i%24)-sx)**2, i))
            groups.append(g)
            anchors.append(anchor)
            start = stop
    return cells, groups, anchors


def routes(ref, query, dev, names):
    require(ref.shape == query.shape and len(ref) == 576 and ref.dtype == query.dtype == torch.bfloat16
            and torch.isfinite(ref).all() and torch.isfinite(query).all(), "invalid native merger rows")
    cells, groups, anchors = geometry(dev[TAPS.index(24)])
    device = ref.device
    background = torch.stack([ref[g].float().mean(0) for g in groups]).to(ref.dtype)
    common = dict(bg_sha=tensor_digest(background), bg_anchors=anchors, overlap=len(set(cells["S"]) & set(cells["W"])))
    data = {}
    for name in names:
        if name in (H24, GLOBAL):
            bins = 8 if name == H24 else 4
            r, ri = pool_reference(ref, (24,24), bins, bins)
            ids = cells["S"] if name == H24 else sorted(topk_stable(dev[TAPS.index(16)], 72))
            sel = {}
        else:
            ref_cells = cells[name[0]]
            ids = cells[name[1]]
            orig = ref[ref_cells]
            raw = orig.roll(7, 0) if name.endswith("-roll") else orig
            ri, perm = torch.tensor(anchors+ref_cells, device=device).sort()
            r = torch.cat([background, raw])[perm]
            restored = r[perm.argsort()]
            changed = int((restored[40:] != orig).any(1).sum())
            require(torch.equal(restored[:40], background) and torch.equal(restored[40:], raw)
                    and (0 < changed <= 24 if name.endswith("-roll") else changed == 0), "inert or misplaced reference change")
            sel = dict(common, raw_cells=ref_cells, changed=changed, raw_sha=tensor_digest(raw),
                       canonical_sha=tensor_digest(raw.roll(-7, 0) if changed else raw))
        qi = torch.tensor(ids, device=device)
        v = query[qi]
        require(len(ri)+len(qi) == 88 and (ri.diff()>0).all() and (qi.diff()>0).all()
                and torch.isfinite(r).all(), "budget or order")
        sel.update(ref_anchors=ri.tolist(), query_cells=ids, comparison="off",
                   row_hashes=identity((r, ri, v, qi, None)))
        data[name] = r, ri, v, qi, sel
    return data


def metadata(sample, pairs, model):
    manifest = sample.manifest_sha256
    files = ("inc_window", "inc_ablate", "inc_native", "inc_relay", "extract", "main_table", "config",
             "cohort", "signals", "lm", "qwen", "adcopilot", "images", "records", "runlog")
    paths = ["pilot.json"] + ["e002/"+name+".py" for name in files]
    return dict(schema="e002/j3-v1", source=str(sample.run), manifest=manifest, model=model, support="R1",
                pairs_sha=digest(pairs), source_files={n:digest(EXP/n) for n in paths},
                arms=list(arms(model, manifest)), cache_audit=CACHE_AUDIT[manifest],
                revisions=load_pilot()["revisions"], selector="Qwen R1 H24", visual_depth=32,
                ad_model=digest(AD_DIR/"modeling_ad_copilot.py") if model=="ad" else None,
                comparison="paired encoder run, zero comparison rows in study arms" if model=="ad" else "none")


@torch.no_grad()
def run(args):
    root = run_dir()
    sample = Sample(args.source.resolve(strict=True))
    require(root.parents[1] == owner(sample)/"work" and args.pairs.resolve() == root/"pairs.json", "private shard")
    pairs = selected(sample, args.pairs)
    ad = args.model == "ad"
    meta = metadata(sample, args.pairs, args.model)
    path = root/"provenance/window.json"
    require(not path.exists() or json.loads(path.read_bytes()) == meta, "changed shard")
    write_json(path, meta)
    fp = digest(path)
    store = Store(root/"answers/window.jsonl")
    expected = {(a,"base",q["question_id"]) for a in meta["arms"] for p in pairs for q in sample.by_pair[p["pair_id"]]}
    for row in store.all():
        require(tuple(row["key"]) in expected and row["fingerprint"]==fp and row["status"]=="passed", "foreign record")
    proof = root/"acceptance/identity.json"
    ledger = Ledger("inc-window", run=root, extra=dict(fingerprint=fp))
    with stage(ledger, pairs=len(pairs), previous=len(store.keys)):
        if ad:
            from .adcopilot import ADHost
            host = ADHost()
            require(host.modeling_sha256 == meta["ad_model"], "AD modeling file")
        else:
            from .qwen import QwenHost
            host = QwenHost()
        for i,pair in enumerate(pairs):
            rid = pair["support"]["R1"]
            ref = load(sample.support_image(rid), host.device)
            ref_sha = tensor_digest(ref[0])
            if not ad:
                rz = host.features(*ref)["z"]
                ledger.add(ref_vision=1)
            for side,item in sample.sides(pair):
                f,info = cache(sample, rid, item)
                ledger.add(cache_hits=1)
                if ad:
                    px = load(sample.data/item["image"], host.device)[0]
                    if "pixels_sha256" in f:
                        require(tensor_digest(px)==f["pixels_sha256"], "X pixel mismatch")
                    feats = host.pair(ref[0], px, taps=())
                    rz, qz = feats["ref"]["z"], feats["qry"]["z"]
                    ledger.add(paired_tower=1)
                else:
                    qz = f["z"].to(host.device)
                    if "ref_z" in f:
                        require(f["ref_z"] == tensor_digest(rz), "X reference mismatch")
                info.update(ref_pixels=ref_sha, ref_z=tensor_digest(rz), query_z=tensor_digest(qz))
                data = routes(rz, qz, f["dev"], meta["arms"])
                for q in sample.questions_of(item["view_id"]):
                    ids = host.ids(q["body"]) if ad else host.lm.ids_for(host.lm.template(q["body"]), [576,576])
                    pos = host.lm.positions(ids, host.grid(2) if ad else grid(host.device))
                    if not i and side=="normal" and q["kind"]=="binary":
                        if ad:
                            base = host.pack(q["body"], (rz,feats["cmp_ref"]), (qz,feats["cmp_qry"]))
                            arm = "ad-paired"
                        else:
                            inp = routes(rz, qz, f["dev"], [GLOBAL])[GLOBAL]
                            base,_ = packed_input(host,q,ids,pos,inp,info)
                            arm = "q16.pool"
                        replay = answer_record(host.lm,base,q,{},"base","R1")
                        write_json(proof,dict(replay,arm=arm,pos=tensor_digest(base.pos),embeds=tensor_digest(base.embeds)))
                        ledger.add(replay=1,replay_tokens=replay["answer"]["steps"])
                    done = {}
                    for a,inp in data.items():
                        key = (a,"base",q["question_id"])
                        if store.has(*key):
                            continue
                        packed,sel = packed_input(host,q,ids,pos,inp,info)
                        signature = (sel["embeds_sha256"], sel["pos_sha256"])
                        if signature in done:
                            prev,prior = done[signature]
                            rec = dict(prior,selection=sel,reused_from=prev,seconds=0.)
                            ledger.add(reused=1)
                        else:
                            rec = answer_record(host.lm,packed,q,sel,"base","R1")
                            require(rec["answer"]["decode_ok"], "decode endpoint")
                            done[signature] = a,rec
                            ledger.add(generations=1,generated_tokens=rec["answer"]["steps"])
                        store.put(key,dict(rec,test="inc-window",arm=a,fingerprint=fp))
            progress(f"{i+1}/{len(pairs)} {pair['pair_id']} {len(store.keys)}/{len(expected)}", run=root)
        require(store.keys == expected, "incomplete window shard")
        ledger.notes(expected=len(expected),answers_sha=digest(store.path),identity=digest(proof))


if __name__ == "__main__":
    run(arguments())
