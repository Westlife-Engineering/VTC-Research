"""M8. True late visual MLP row reduction, with dense and bypass controls."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from . import inc_compact_vision as vision, inc_regrid, inc_native
from .cohort import Sample
from .config import EXP, digest, run_dir
from .images import load
from .inc_ablate import packed_input
from .inc_cascade import ARM, X_MANIFEST
from .inc_fuse import require
from .inc_guard_band import Y_MANIFEST
from .inc_mlp import TAPS, summary
from .inc_relay import selected
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

SIZES = {X_MANIFEST:360,Y_MANIFEST:720}
MODES = vision.MODES
FILES = ["e002/"+f+".py" for f in (
    "inc_compact","inc_compact_vision","inc_mlp_hook","inc_mlp","inc_regrid","inc_regrid_vision",
    "inc_native","inc_ablate","inc_context","inc_relay","signals","qwen","lm","main_table","runlog",
    "inc_fuse","config","images","cohort","records","inc_cascade","inc_guard_band")]+["pilot.json"]


def provenance(source, manifest, support, pairs, files=None):
    folder = source.parent/"summary"
    old = ["short"]+(["mlp"] if manifest==X_MANIFEST else [])
    return dict(schema="M8-v1", source=str(source), manifest=manifest, pairs=digest(pairs), support=support,
                parents={f:digest(folder/f/"audit.json") for f in old}, arm=ARM, modes=list(MODES),
                taps=list(TAPS), files={f:(digest(EXP/f) if files is None else files[f]) for f in FILES})


def measure(v, original):
    d = (v.float()-original.float()).reshape(-1,v.size(-1))
    return dict(changed_rows=int((d!=0).any(1).sum()), max_abs=float(d.abs().max()),
                relative_l2=float(d.norm()/original.float().norm().clamp_min(1.e-30)))


def tower(host, pixels, ref):
    inputs, tracks, proofs = {}, {}, {}
    for m in MODES:
        with vision.patch(host.vi,m) as trace:
            t = host.features(*pixels,taps=TAPS)
        tracks[m] = t
        checked = vision.validate(trace,m)
        if m=="a":
            raw,route = inc_regrid.route(t,ref,"a")
            r,ri,_,qi,_ = raw
        q = t["z"].index_select(0,qi)
        inputs[m] = (r,ri,q,qi,dict(ref_anchors=ri.tolist(),query_cells=qi.tolist()))
        proof = dict(taps=summary(t),rows=inc_native.identity(inputs[m]),trace=trace,
                     audit=checked,questions={})
        proofs[m] = proof
        require(all(proof["taps"][k]==proofs["a"]["taps"][k] for k in ("h16","h24")),
                "selector changed")
        if m=="c":
            proof["drift"] = {k:measure(t[k],tracks["b"][k]) for k in ("h31","h32","z")}
            proof["drift"]["chosen"] = measure(q,inputs["b"][2])
    require(proofs["a"]["rows"]==route["rows"],"selection")
    return inputs,proofs,route


def origin(m, kind, manifest, earlier, first):
    if m=="a" or (m=="b" and manifest==X_MANIFEST and kind=="binary"):
        return "replay" if first else "reuse"
    return "alias" if earlier is not None else "new"


def read_out(host, manifest, inputs, proofs, q, support, rid, first, fingerprint, store, ledger):
    lm = host.lm
    require(q["prefix"]==lm.prefix,"prefix")
    ids = lm.ids_for(lm.template(q["body"]),[576,576])
    pos = lm.positions(ids,grid(host.device))
    variant = "base" if support=="R1" else "r2"
    earlier = {}
    for mode in MODES:
        d = proofs[mode]
        packed,sel = packed_input(host,q,ids,pos,inputs[mode],
            dict(support=support,support_view_id=rid,row_hashes=d["rows"]))
        sig = tuple(sel[k] for k in ("template_sha256","pos_sha256","embeds_sha256"))
        alias = earlier.get(sig)
        if alias is not None:
            require(d["rows"]==proofs[alias]["rows"], "alias")
        source = origin(mode,q["kind"],manifest,alias,first)
        v = q["question_id"]
        d["questions"][v] = dict(selection=sel,origin=source,alias=alias)
        earlier.setdefault(sig,mode)
        ledger.add(**{source:1})
        if source in ("alias","reuse"):
            continue
        data = answer_record(lm,packed,q,sel,variant,support)
        require(data["answer"]["decode_ok"],"decode")
        data.update(arm=ARM,mode=mode,origin=source,fingerprint=fingerprint,test="inc-compact")
        store.put((ARM,mode,v),data)
        ledger.add(generations=1,tokens=data["answer"]["steps"])


@torch.no_grad()
def run(source,pairs,support):
    from .qwen import QwenHost
    out = run_dir()
    root = out.parents[2]
    require(__debug__ and source==root/"dataset" and out.parent==root/"work/compact01"
            and pairs.resolve()==out/"pairs.json","private shard")
    sample = Sample(source)
    h = sample.manifest_sha256
    batch = selected(sample,pairs)
    require(h in SIZES and len(sample.pairs)==SIZES[h],"pool")
    proof = out/"provenance/compact.json"
    store = Store(out/"answers/compact.jsonl")
    cert = Store(out/"provenance/items.jsonl")
    require(not store.path.exists() and not cert.path.exists() and not proof.exists(),"new shard")
    write_json(proof,provenance(source,h,support,pairs))
    fp = digest(proof)
    ledger = Ledger("inc-compact",run=out,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(batch)):
        host = QwenHost()
        require(host.lm.text.config._attn_implementation=="sdpa","attention")
        cache = {}
        left = Counter(p["support"][support] for p in batch)
        for j,p in enumerate(batch):
            rid = p["support"][support]
            if rid not in cache:
                px = load(sample.support_image(rid),host.device)
                ref = host.features(*px,taps=TAPS)
                cache[rid] = ref,dict(taps=summary(ref),pixels=tensor_digest(px[0]))
                ledger.add(supports=1)
            ref,signature = cache[rid]
            for role,item in sample.sides(p):
                v = item["view_id"]
                pixels = load(sample.data/item["image"],host.device)
                inputs,modes,route = tower(host,pixels,ref)
                for q in sample.questions_of(v):
                    read_out(host,h,inputs,modes,q,support,rid,j==0,fp,store,ledger)
                cert.put((v,),dict(view_id=v,pair_id=p["pair_id"],role=role,image=item["image_sha256"],
                    fingerprint=fp,support=support,support_view=rid,ref=signature,
                    pixels=tensor_digest(pixels[0]),route=route,modes=modes))
                ledger.add(queries=1,query_tower=len(MODES))
            left[rid]-=1
            if not left[rid]:
                del cache[rid]
            if j%5==0:
                progress(f"compact {support} {j+1}/{len(batch)}")
        require(not cache and len(cert.keys)==2*len(batch),"coverage")
        ledger.notes(certificates=digest(cert.path),answers=digest(store.path),n=len(store.keys))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--support",choices=("R1","R2"),required=True)
    run(**vars(p.parse_args()))
