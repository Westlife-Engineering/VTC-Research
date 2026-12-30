"""C1. Direction specificity of readout changes among the same peripheral recipients."""
import argparse
from collections import Counter
from pathlib import Path

import torch

from . import inc_restore as restore, inc_recipient_op as op
from .inc_restore import design, vision, inc_native, b8, MODELS
from .cohort import Sample
from .config import EXP,digest,run_dir
from .images import load
from .inc_ablate import packed_input
from .inc_cascade import X_MANIFEST
from .inc_fuse import require
from .inc_relay import selected
from .main_table import answer_record,grid
from .records import Store
from .runlog import Ledger,progress,stage,tensor_digest,write_json

REGIONS = ("t","p")
ARMS = ("x","r","h","v","f","b","d","n")
FILES = restore.FILES + ["e002/inc_recipient.py","e002/inc_recipient_op.py"]


def header(source,pairs,s,model,files=None):
    return dict(schema="C1-v1",manifest=X_MANIFEST,model=model,support=s,source=str(source),pairs=digest(pairs),
                arms=list(ARMS),regions=list(REGIONS),parent=restore.header(source,pairs,s,model,files),
                files={k:digest(EXP/k) if files is None else files[k] for k in FILES})


def question(host,model,pixels,ref,query,q,entry,trials,first,fp,ledger,store,study=None):
    """Shared S9 replay and answer path for C1, V4 and V5."""
    actions = ARMS if study is None else study.arms
    name = "recipient" if study is None else study.name
    ad = model=="ad"
    lm = host.lm
    device = host.device
    s,rid = entry["support"],entry["ref"]
    require(lm.prefix==q["prefix"] and q["kind"]=="binary" and
            tensor_digest(pixels[0])==entry["ref_pixels"] and tensor_digest(query[0])==entry["query_pixels"],
            "M7 input")
    ids = host.ids(q["body"]) if ad else lm.ids_for(lm.template(q["body"]),[576,576])
    pos = lm.positions(ids,host.grid(2) if ad else grid(host.device))
    require(len(trials)==1,"fixed S9 design")
    cells = trials[0]["readable"]
    keep = torch.tensor(cells,device=device)
    if getattr(study,"tower",None):
        reference,inputs,trace = study.tower(host,pixels,query,ad,trials[0],entry)
    else:
        reference,variants,trace = vision.encode(host,pixels,query,ad,trials[0]["truth"],[trials[0]["placebo"]])
        (arms,) = variants
        require(tensor_digest(arms["a"])==entry["query_sha"],"stock replay")
        inputs = {}
        for region in REGIONS:
            x = arms[region].index_select(0,keep)
            y = arms["r"+region].index_select(0,keep)
            if study is None:
                alternatives,witness = op.build(x,y,cells)
            else:
                alternatives,witness = study.build(x,y,cells,q,model,s,region)
            inputs[region] = dict(x=x,r=y,**alternatives),witness
    ledger.add(**trace["counts"])
    reference = reference if ad else ref
    whole = torch.arange(576,device=device)
    require(len(trials)==1 and trials[0]["support_id"]==rid and tensor_digest(reference)==entry["ref_z_sha"],
            "fixed reference")
    regions, earlier = {}, {}
    for region in REGIONS:
        outputs,witness = inputs[region]
        require(set(outputs)==set(actions),"recipient alternatives")
        links = {}
        for a in actions:
            inp = reference,whole,outputs[a],keep,{}
            rows = inc_native.identity(inp)
            packed,sel = packed_input(host,q,ids,pos,inp,dict(row_hashes=rows,support=s,support_view_id=rid))
            sig = tuple(sel[k] for k in ("template_sha256","pos_sha256","embeds_sha256"))
            prior = earlier.get(sig)
            key = [region,a,q["question_id"]]
            if prior:
                require(prior[1]==rows,"alias collision")
                src = "alias"
            elif a in ("x","r"):
                src = "replay" if first else "reuse"
            else:
                src = "new"
            earlier.setdefault(sig,(key,rows))
            links[a] = dict(origin=src,selection=sel,alias=prior[0] if prior else None)
            ledger.add(**{src:1})
            if src in ("reuse","alias"):
                continue
            row = answer_record(lm,packed,q,sel,a,s)
            require(row["answer"]["decode_ok"],"decode")
            row.update(test="inc-"+name,arm=region,model=model,fingerprint=fp,origin=src)
            store.put(tuple(key),row)
            ledger.add(generations=1,tokens=row["answer"]["steps"])
        regions[region] = dict(witness=witness,links=links)
    return dict(ref=rid,ref_z=entry["ref_z_sha"],ref_pixels=entry["ref_pixels"],query_pixels=entry["query_pixels"],
                m7=entry["row_sha"],trace=trace,regions=regions)


@torch.no_grad()
def run(source,pairs,model,support,study=None,*,parent=None):
    from .qwen import QwenHost
    from .adcopilot import ADHost
    out = run_dir()
    root = out.parents[2]
    name = "recipient" if study is None else study.name
    actions = ARMS if study is None else study.arms
    configure = header if study is None else study.header
    require(__debug__ and source==root/"dataset" and out.parent==root/f"work/{name}01"
            and pairs.resolve()==out/"pairs.json","private shard")
    sample = Sample(source)
    require(sample.manifest_sha256==X_MANIFEST and len(sample.pairs)==360,"X only")
    parent = root if parent is None else parent
    trials = design.index(parent)
    batch = selected(sample,pairs)
    endpoints,_ = b8.index(parent)
    proof = out/f"provenance/{name}.json"
    cert = Store(out/"provenance/items.jsonl")
    store = Store(out/f"answers/{name}.jsonl")
    require(not any(p.exists() for p in (proof,store.path,cert.path)),"new shard")
    write_json(proof,configure(source,pairs,support,model))
    fp = digest(proof)
    ledger = Ledger("inc-"+name,run=out,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(batch)):
        ad = model=="ad"
        host = ADHost() if ad else QwenHost()
        require(host.lm.text.config._attn_implementation=="sdpa","attention")
        left = Counter(p["support"][support] for p in batch)
        cache = {}
        for j,p in enumerate(batch):
            rid = p["support"][support]
            docs = trials[p["pair_id"],support][:1]
            if rid not in cache:
                px = load(sample.support_image(rid),host.device)
                cache[rid] = px,None if ad else host.features(*px,taps=(16,24))["z"]
                ledger.add(supports=1,ref_tower=int(not ad))
            pixels,ref = cache[rid]
            for role,item in sample.sides(p):
                v = item["view_id"]
                q = sample.by_question[v+"::binary"]
                entry = endpoints[model,support,v]
                require(entry["query_cells"]==endpoints["qwen",support,v]["query_cells"] and entry["ref"]==rid,
                        "M7 coordinates")
                query = load(sample.data/item["image"],host.device)
                data = question(host,model,pixels,ref,query,q,entry,docs,j==0,fp,ledger,store,study)
                cert.put((v,),dict(view_id=v,pair_id=p["pair_id"],role=role,image=item["image_sha256"],
                    model=model,support=support,fingerprint=fp,**data))
                ledger.add(queries=1,tests=len(REGIONS)*len(actions))
            left[rid]-=1
            if not left[rid]:
                del cache[rid]
            progress(f"{name} {model} {support} {j+1}/{len(batch)} {len(store.keys)}")
        require(not cache and len(cert.keys)==2*len(batch),"coverage")
        ledger.notes(answers=digest(store.path),certificates=digest(cert.path),n=len(store.keys))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--support",choices=("R1","R2"),required=True)
    p.add_argument("--model",choices=MODELS,required=True)
    run(**vars(p.parse_args()))
