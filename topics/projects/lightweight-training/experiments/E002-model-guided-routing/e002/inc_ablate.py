"""L6. AD-Copilot raw and comparison row controls on X, all R1 questions.

Always run the complete paired AD tower (including the comparison encoder).
Only the decoder inputs change. H24 selects physical indices using the pinned
Qwen cache. Every delivered feature value is native to AD. In particular,
retained comparison rows can carry information from both uncompressed images.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .cohort import Sample, view_key
from .config import AD_DIR, EXP, digest, run_dir
from .extract import TAPS
from .images import load
from .inc_native import assemble, same
from .inc_relay import selected
from .main_table import answer_record
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json
from .signals import pool_reference, random_control, topk_stable

# Raw transform and source of the second slot's comparison rows. The first
# slot uses cmp_ref whenever any comparison rows are present.
ARMS = {
    "ad-paired": ("full", "qry"),
    "ad-nocmp": ("full", "off"),
    "ad-rand100": ("random", "qry"),
    "ad-refcmp": ("full", "ref"),
    "ad-h24-nocmp": ("h24", "off"),
    "ad-h24-paired": ("h24", "qry"),
    "ad-h24-refcmp": ("h24", "ref"),
}


def arguments(check=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--pairs", type=Path, required=True)
    if check:
        p.add_argument("--runs", type=Path, nargs="+", required=True)
        p.add_argument("--out", type=Path, required=True)
    return p.parse_args()


def metadata(sample, pairfile):
    files = ("pilot.json", "e002/inc_ablate.py", "e002/main_table.py", "e002/lm.py", "e002/inc_native.py",
             "e002/adcopilot.py", "e002/signals.py", "e002/extract.py", "e002/images.py", "e002/config.py")
    return dict(schema="e002/ad-ablate-v1", source=str(sample.run), manifest=sample.manifest_sha256,
                revision=AD_DIR.name, model_file=digest(AD_DIR/"modeling_ad_copilot.py"),
                source_files={name:digest(EXP/name) for name in files}, pairs_sha=digest(pairfile),
                support="R1", arms={k:list(v) for k,v in ARMS.items()}, raw_tower_depth=32,
                comparison_encoder="both images in all arms", h24_selector="Qwen R1 dev[24], original 576 cells")


def read_cache(sample, refid, item):
    path = sample.run.parent/"cache/features/qwen"/(view_key(item["view_id"])+".pt")
    state = torch.load(path, weights_only=True, map_location="cpu")
    if not (state["manifest"] == sample.manifest_sha256 and state["support_view_id"] == refid
            and state["support"] == "R1" and state["view_id"] == item["view_id"]
            and state["image"] == item["image_sha256"] and tuple(state["taps"]) == TAPS
            and state["dev"].shape == (len(TAPS),576)):
        raise ValueError("H24 cache identity")
    info = dict(support_view_id=refid, source=str(path), source_hash=digest(path),
                query_pixels=state["pixels_sha256"], support="R1")
    return state["dev"][TAPS.index(24)], info


def kept(seed, device):
    deleted = set(random_control(seed, "L6", 576, (), 100))
    return torch.tensor([i for i in range(576) if i not in deleted], device=device)


def routes(feats, scores, ref_seed, query_seed):
    r, q = feats["ref"]["z"], feats["qry"]["z"]
    cr, cq = feats["cmp_ref"], feats["cmp_qry"]
    for x, n in ((r,576), (q,576), (cr,100), (cq,100)):
        if x.shape != (n,r.size(1)) or x.dtype != torch.bfloat16 or not torch.isfinite(x).all():
            raise ValueError("invalid AD features")
    full = torch.arange(576, device=r.device)
    ir, iq = kept(ref_seed,r.device), kept(query_seed,r.device)
    avg, anchors = pool_reference(r,(24,24),8,8)
    cells = torch.tensor(sorted(topk_stable(scores,24)), device=r.device)
    inputs = {"full": (r,full,q,full), "random": (r[ir],ir,q[iq],iq), "h24": (avg,anchors,q[cells],cells)}
    cmp_index = torch.arange(576,676,device=r.device)
    if torch.equal(cr,cq):
        raise ValueError("query comparison replacement is inert")
    cmp_hash = {"ref":tensor_digest(cr), "qry":tensor_digest(cq), "off":None}
    out = {}
    for mode,(rv,ri,qv,qi) in inputs.items():
        raw_hashes = [tensor_digest(t) for t in (rv,qv)]
        for arm,(raw,cmp) in ARMS.items():
            if raw != mode:
                continue
            sel = dict(raw=raw, comparison=cmp, ref_anchors=ri.tolist(), query_cells=qi.tolist(),
                       raw_hashes=raw_hashes, comparison_hashes=[cmp_hash["ref" if cmp!="off" else "off"],cmp_hash[cmp]])
            values = (rv,ri,qv,qi)
            if cmp != "off":
                values = (torch.cat([rv,cr]),torch.cat([ri,cmp_index]),
                          torch.cat([qv,cq if cmp=="qry" else cr]),torch.cat([qi,cmp_index]))
            out[arm] = (*values,sel)
    return out


def packed_input(host, q, ids, pos, inp, info):
    packed = assemble(host,q,ids,pos,inp)
    keep = torch.ones(ids.size(1),dtype=torch.bool)
    for (start,end),index in zip(host.lm.layout(ids),packed.index):
        keep[start:end] = False
        keep[index.cpu()] = True
    if not torch.equal(packed.pos.cpu(),pos.cpu()[:,:,keep]):
        raise ValueError("text or vision positions moved")
    sel = dict(inp[-1], **info, template_sha256=tensor_digest(ids), pos_sha256=tensor_digest(packed.pos),
               endpoint=int(packed.pos.max()), embeds_sha256=tensor_digest(packed.embeds))
    return packed,sel


def witness(host, q, pixels, feats, packed, record):
    direct = host.pack(q["body"],(feats["ref"]["z"],feats["cmp_ref"]),(feats["qry"]["z"],feats["cmp_qry"]))
    if not torch.equal(direct.embeds,packed.embeds) or not torch.equal(direct.pos,packed.pos):
        raise ValueError("unmodified input changed")
    stock = host.stock_first_logits(host.stock_inputs(q["body"],*pixels))
    mine = host.lm.first_logits(packed)
    if not torch.equal(mine,stock) or not torch.isfinite(mine).all():
        raise ValueError("stock logits differ")
    other = answer_record(host.lm,direct,q,{}, "base","R1")
    if not same(record,other) or record["answer"]["library_token"] != int(stock.argmax()):
        raise ValueError("unchanged AD answer differs")
    return dict(key=["ad-paired","base",q["question_id"]], stock=tensor_digest(stock),
                packed=tensor_digest(mine), scores=other["scores"], answer=other["answer"])


@torch.no_grad()
def run(args):
    from .adcopilot import ADHost
    root, src = run_dir(),args.source.resolve(strict=True)
    if root.parents[1] != src.parent/"work" or args.pairs.resolve() != root/"pairs.json":
        raise ValueError("use a private dispatch shard")
    sample = Sample(src)
    pairs = selected(sample,args.pairs)
    meta = metadata(sample,args.pairs)
    path = root/"provenance/ablate.json"
    if path.exists() and json.loads(path.read_text()) != meta:
        raise ValueError("changed shard metadata")
    write_json(path,meta)
    fp = digest(path)
    expected = {(arm,"base",q["question_id"]) for p in pairs for q in sample.by_pair[p["pair_id"]] for arm in ARMS}
    store = Store(root/"answers/ablate.jsonl")
    for row in store.all():
        if row["fingerprint"] != fp or row["status"] != "passed" or tuple(row["key"]) not in expected:
            raise ValueError("foreign answer")
    ledger = Ledger("inc-ablate",run=root,extra=dict(fingerprint=fp))
    proof = root/"acceptance/identity.json"
    with stage(ledger,pairs=len(pairs),previous=len(store.keys)):
        host = ADHost()
        assert host.modeling_sha256 == meta["model_file"]
        for i,pair in enumerate(pairs):
            refid = pair["support"]["R1"]
            ref = load(sample.support_image(refid),host.device)[0]
            ref_hash = tensor_digest(ref)
            ref_seed = sample.support_rows[refid]["resized_sha256"]
            for side,item in sample.sides(pair):
                scores,info = read_cache(sample,refid,item)
                query = load(sample.data/item["image"],host.device)[0]
                if tensor_digest(query) != info["query_pixels"]:
                    raise ValueError("AD / Qwen pixel mismatch")
                info["ref_pixels"] = ref_hash
                feats = host.pair(ref,query,taps=())
                data = routes(feats,scores,ref_seed,item["resized_sha256"])
                ledger.add(paired_tower=1,cache_hits=1)
                for q in sample.questions_of(item["view_id"]):
                    ids = host.ids(q["body"])
                    pos = host.lm.positions(ids,host.grid(2))
                    for arm in ARMS:
                        key = (arm,"base",q["question_id"])
                        if store.has(*key):
                            continue
                        packed,sel = packed_input(host,q,ids,pos,data[arm],info)
                        record = answer_record(host.lm,packed,q,sel,"base","R1")
                        if not record["answer"]["decode_ok"]:
                            raise ValueError("decode positions")
                        if i==0 and side=="normal" and q["kind"]=="binary" and arm=="ad-paired":
                            write_json(proof,witness(host,q,(ref,query),feats,packed,record))
                            ledger.add(stock=1,logits=1,replay=1,replay_tokens=record["answer"]["steps"])
                        store.put(key,dict(record,fingerprint=fp,arm=arm,test="inc-ablate"))
                        ledger.add(generations=1,generated_tokens=record["answer"]["steps"])
            progress(f"{i+1}/{len(pairs)} {pair['pair_id']} {len(store.keys)}/{len(expected)}",run=root)
        assert store.keys == expected
        ledger.notes(expected=len(expected),answers_sha=digest(store.path),identity=digest(proof))


if __name__ == "__main__":
    run(arguments())
