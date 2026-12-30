"""M9. Final vision writing, with a fixed native selector. No use of masks in the worker."""
import argparse
from collections import Counter
from pathlib import Path

import torch

from . import inc_mlp, inc_native, inc_subspace as b8, signals
from . import inc_terminal_angle as op, inc_terminal_vision as vision
from .cohort import Sample
from .config import EXP, digest, run_dir
from .images import load
from .inc_ablate import packed_input
from .inc_cascade import ARM, X_MANIFEST
from .inc_fuse import require
from .inc_relay import selected
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

FILES = sorted(set(inc_mlp.FILES+b8.FILES+["e002/"+i+".py" for i in
    ("inc_terminal","inc_terminal_vision","inc_terminal_angle","signals","vision","images")]))
MODELS = ("qwen","ad")
DISTANCE = 14*576*4*4


def provenance(source,pairs,model,support,files=None):
    require(op.NATURAL==vision.MODES,"readout order")
    return dict(schema="M9-v1",source=str(source),manifest=X_MANIFEST,model=model,support=support,
                pairs=digest(pairs),arm=ARM,arms=list(op.ARMS),distances=list(vision.DISTANCE_ORDER),
                taps=list(inc_mlp.TAPS),thresholds=[op.FLOOR,op.CAP,op.LIMIT],
                parents={k:digest(source.parent/f"summary/{k}/audit.json") for k in
                         ("mlp","short","subspace-design","subspace-proof")},
                files={f:digest(EXP/f) if files is None else files[f] for f in FILES})


def read_out(host,model,inputs,entry,q,first,fp,store,ledger,*,arms=op.ARMS,test="inc-terminal"):
    lm = host.lm
    require(q["prefix"]==lm.prefix,"prefix")
    ad = model=="ad"
    ids = host.ids(q["body"]) if ad else lm.ids_for(lm.template(q["body"]),[576,576])
    pos = lm.positions(ids,host.grid(2) if ad else grid(host.device))
    s,v = entry["support"],q["question_id"]
    previous,links = {},{}
    for a in arms:
        inputs_a = inputs[a]
        rows = inc_native.identity(inputs_a)
        packed,sel = packed_input(host,q,ids,pos,inputs_a,
            dict(support=s,support_view_id=entry["ref"],row_hashes=rows))
        if a=="a":
            require(rows==entry["row_hashes"],"M7 identity")
        key = tuple(sel[k] for k in ("template_sha256","pos_sha256","embeds_sha256"))
        same = previous.get(key)
        if same is not None:
            require(rows==links[same]["selection"]["row_hashes"],"alias collision")
        canon = a=="a" and (not ad or q["kind"]=="binary")
        source = ("replay" if first else "reuse") if canon else ("alias" if same is not None else "new")
        links[a] = dict(selection=sel,origin=source,alias=same)
        previous.setdefault(key,a)
        ledger.add(**{source:1})
        if source in ("reuse","alias"):
            continue
        record = answer_record(lm,packed,q,sel,a,s)
        require(record["answer"]["decode_ok"],"decode position")
        record.update(test=test,model=model,fingerprint=fp,arm=a,origin=source)
        store.put((a,v),record)
        ledger.add(generations=1,tokens=record["answer"]["steps"])
    return links


def item(host,model,px,ref,query,entry,dist,tape):
    ad = model=="ad"
    cells = entry["query_cells"]
    require(tensor_digest(px[0])==entry["ref_pixels"] and tensor_digest(query[0])==entry["query_pixels"],
            "M7 pixels")
    current,live,writes,values,trace = vision.encode(host,ad,px,query,ref,cells)
    require(trace["live"]["z"]==entry["query_sha"] and trace["ref"]["z"]==entry["ref_z_sha"],
            "M7 merger")
    packet = op.encode(writes)
    rotated,info = op.rotate(packet)
    require(all(info["rows"][a]==trace["writes"][a] for a in op.NATURAL),"natural rows moved")
    i,j = tape.tell(),dist.tell()
    require(tape.write(packet)==op.BYTES and dist.write(values.tobytes())==DISTANCE,"short writes")
    r,ri = signals.pool_reference(current["z"],(24,24),4,4)
    qi = torch.tensor(cells,device=host.device)
    require(ri.tolist()==entry["ref_anchors"] and
            torch.equal(rotated["a"].to(host.device),live["z"].index_select(0,qi)),"M7 control")
    inputs = {a:(r,ri,rotated[a].to(host.device),qi,dict(ref_anchors=ri.tolist(),query_cells=cells))
              for a in op.ARMS}
    proof = dict(trace=trace,angle=info,offset=i,distance=j,ref_pixels=entry["ref_pixels"],
                 query_pixels=entry["query_pixels"],row_sha=entry["row_sha"],questions={})
    return inputs,proof


@torch.no_grad()
def run(source,pairs,model,support):
    from .adcopilot import ADHost
    from .qwen import QwenHost
    out = run_dir()
    root = out.parents[2]
    require(__debug__ and source==root/"dataset" and out.parent==root/"work/terminal01"
            and pairs.resolve()==out/"pairs.json","private shard")
    sample = Sample(source)
    require(sample.manifest_sha256==X_MANIFEST and len(sample.pairs)==360,"X")
    batch = selected(sample,pairs)
    inputs,_ = b8.index(root)
    front = out/"provenance"
    header = front/"terminal.json"
    store = Store(out/"answers/terminal.jsonl")
    cert = Store(front/"items.jsonl")
    raw,dist = front/"natural.bin",front/"distance.bin"
    require(not any(p.exists() for p in (header,raw,dist,cert.path,store.path)),"new shard")
    write_json(header,provenance(source,pairs,model,support))
    fp = digest(header)
    ledger = Ledger("inc-terminal",run=out,extra=dict(fingerprint=fp))
    ad = model=="ad"
    with stage(ledger,pairs=len(batch)):
        host = ADHost() if ad else QwenHost()
        require(host.lm.text.config._attn_implementation=="sdpa","attention")
        left = Counter(p["support"][support] for p in batch)
        cache = {}
        with raw.open("xb") as tape, dist.open("xb") as distance:
            for j,p in enumerate(batch):
                rid = p["support"][support]
                if rid not in cache:
                    px = load(sample.support_image(rid),host.device)
                    cache[rid] = px,None if ad else host.features(*px,taps=inc_mlp.TAPS)
                    ledger.add(supports=1,ref_tower=int(not ad))
                px,ref = cache[rid]
                for role,obj in sample.sides(p):
                    v = obj["view_id"]
                    entry = inputs[model,support,v]
                    require(entry["ref"]==rid and inputs["qwen",support,v]["query_cells"]==entry["query_cells"],
                            "coordinate source")
                    query = load(sample.data/obj["image"],host.device)
                    variants,doc = item(host,model,px,ref,query,entry,distance,tape)
                    for q in sample.questions_of(v):
                        doc["questions"][q["question_id"]] = read_out(host,model,variants,entry,q,j==0,
                                                                      fp,store,ledger)
                    cert.put((v,),dict(view_id=v,pair_id=p["pair_id"],role=role,image=obj["image_sha256"],
                        fingerprint=fp,support=support,support_view=rid,model=model,**doc))
                    ledger.add(queries=1,paired_tower=int(ad),query_tower=int(not ad),merger_replays=13)
                left[rid]-=1
                if not left[rid]:
                    del cache[rid]
                progress(f"terminal {model} {support} {j+1}/{len(batch)} {len(store.keys)}")
        require(not cache and len(cert.keys)==len(batch)*2,"coverage")
        ledger.notes(certificates=digest(cert.path),answers=digest(store.path),n=len(store.keys),
                     distance=digest(dist),natural=digest(raw))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--support",choices=("R1","R2"),required=True)
    p.add_argument("--model",choices=MODELS,required=True)
    run(**vars(p.parse_args()))
