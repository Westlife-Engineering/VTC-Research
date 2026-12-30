"""Z4. Two states per cell in local vision blocks. Keep all four rotary positions."""
import argparse
from collections import Counter
from pathlib import Path

import torch

from . import inc_pairgrid_vision as vision, inc_regrid
from .cohort import Sample
from .config import EXP, digest, run_dir
from .images import load
from .inc_ablate import packed_input
from .inc_cascade import ARM, X_MANIFEST
from .inc_fuse import require
from .inc_pairgrid_vision import TAPS
from .inc_relay import selected
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

SIZES = {X_MANIFEST:360}
MODES = vision.MODES
FILES = ["e002/"+f+".py" for f in (
    "inc_pairgrid","inc_pairgrid_vision","inc_pairgrid_groups","vision","features","inc_cheapgeo","inc_regrid","inc_regrid_vision",
    "inc_native","inc_ablate","inc_context","inc_relay","signals","qwen","lm","main_table","runlog",
    "inc_fuse","config","images","cohort","records","inc_cascade","inc_rank")]+["pilot.json"]


def provenance(source, manifest, support, pairs, files=None):
    folder = source.parent/"summary"
    old = ["short"]
    return dict(schema="Z4-v1", source=str(source), manifest=manifest, pairs=digest(pairs), support=support,
                parents={f:digest(folder/f/"audit.json") for f in old}, arm=ARM, modes=list(MODES),
                taps=list(TAPS), files={f:(digest(EXP/f) if files is None else files[f]) for f in FILES})


def linked_route(query,ref):
    raw,d = inc_regrid.route(query,ref,"a")
    d["sources"] = {k:{key:tensor_digest(t[key]) for key in TAPS}
                    for k,t in (("query",query),("ref",ref))}
    return raw,d


def tower(host, pixels, refs):
    query,info = vision.encode(host.vi,pixels)
    inputs,modes = {},{}
    for m in MODES:
        raw,d = linked_route(query[m],refs[m])
        inputs[m] = (*raw[:4],dict(ref_anchors=d["anchors"],query_cells=d["cells"]))
        modes[m] = d
    return inputs,modes,info


def read_out(host, inputs, proofs, q, support, rid, first, fingerprint, store, ledger):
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
        source = ("replay" if first else "reuse") if mode=="a" else ("alias" if alias else "new")
        v = q["question_id"]
        d["questions"][v] = dict(selection=sel,origin=source,alias=alias)
        earlier.setdefault(sig,mode)
        ledger.add(**{source:1})
        if source in ("alias","reuse"):
            continue
        data = answer_record(lm,packed,q,sel,variant,support)
        require(data["answer"]["decode_ok"],"decode")
        data.update(arm=ARM,mode=mode,origin=source,fingerprint=fingerprint,test="inc-pairgrid")
        store.put((ARM,mode,v),data)
        ledger.add(generations=1,tokens=data["answer"]["steps"])


@torch.no_grad()
def run(source,pairs,support):
    from .qwen import QwenHost
    out = run_dir()
    root = out.parents[2]
    require(__debug__ and source==root/"dataset" and out.parent==root/"work/pairgrid01"
            and pairs.resolve()==out/"pairs.json","private shard")
    sample = Sample(source)
    h = sample.manifest_sha256
    batch = selected(sample,pairs)
    require(h in SIZES and len(sample.pairs)==SIZES[h],"pool")
    proof = out/"provenance/pairgrid.json"
    store = Store(out/"answers/pairgrid.jsonl")
    cert = Store(out/"provenance/items.jsonl")
    require(not store.path.exists() and not cert.path.exists() and not proof.exists(),"new shard")
    write_json(proof,provenance(source,h,support,pairs))
    fp = digest(proof)
    ledger = Ledger("inc-pairgrid",run=out,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(batch)):
        host = QwenHost()
        require(host.lm.text.config._attn_implementation=="sdpa","attention")
        cache = {}
        left = Counter(p["support"][support] for p in batch)
        for j,p in enumerate(batch):
            rid = p["support"][support]
            if rid not in cache:
                px = load(sample.support_image(rid),host.device)
                cache[rid] = vision.encode(host.vi,px)
                vision.validate(cache[rid][1])
                ledger.add(supports=1,support_tower=len(MODES))
            ref,signature = cache[rid]
            for role,item in sample.sides(p):
                v = item["view_id"]
                pixels = load(sample.data/item["image"],host.device)
                inputs,modes,info = tower(host,pixels,ref)
                vision.validate(info)
                for q in sample.questions_of(v):
                    read_out(host,inputs,modes,q,support,rid,j==0,fp,store,ledger)
                cert.put((v,),dict(view_id=v,pair_id=p["pair_id"],role=role,image=item["image_sha256"],
                    fingerprint=fp,support=support,support_view=rid,ref=signature,
                    query=info,modes=modes))
                ledger.add(queries=1,query_tower=len(MODES))
            left[rid]-=1
            if not left[rid]:
                del cache[rid]
            if j%5==0:
                progress(f"pairgrid {support} {j+1}/{len(batch)}")
        require(not cache and len(cert.keys)==2*len(batch),"coverage")
        ledger.notes(certificates=digest(cert.path),answers=digest(store.path),n=len(store.keys))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--support",choices=("R1","R2"),required=True)
    run(**vars(p.parse_args()))
