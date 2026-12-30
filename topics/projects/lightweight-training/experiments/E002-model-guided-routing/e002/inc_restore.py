"""S10. Restore the original direct rows and change only the exposed outside readouts."""
import argparse
from collections import Counter
from pathlib import Path

import torch

from . import inc_isolate, inc_native, inc_restore_input as design, inc_restore_vision as vision
from . import inc_subspace as b8, signals
from .cohort import Sample
from .config import EXP,digest,run_dir
from .images import load
from .inc_ablate import packed_input
from .inc_cascade import X_MANIFEST
from .inc_fuse import require
from .inc_relay import selected
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger,progress,stage,tensor_digest,write_json

ARMS = ("a","t","p","rt","rp")
ROUTES = ("u","d","k")
MODELS = ("ad","qwen")
FILES = sorted(set(inc_isolate.FILES+b8.FILES+["e002/"+m+".py" for m in
    ("inc_restore","inc_restore_vision","inc_restore_input","inc_outside","inc_subcell")]))


def header(source,pairs,s,model,files=None):
    return dict(schema="S10-v1",manifest=X_MANIFEST,model=model,support=s,source=str(source),pairs=digest(pairs),
        arms=list(ARMS),routes=list(ROUTES),parents={p:digest(source.parent/f"summary/{p}/audit.json")
        for p in ("isolate","isolate-input","restore-input","subspace-design","subspace-proof","mlp")},
        files={k:digest(EXP/k) if files is None else files[k] for k in FILES})


def merge(original,alternate,keep,direct,core):
    """All input and output rows remain in raster order."""
    full = original.clone()
    u = alternate.index_select(0,keep)
    full.index_copy_(0,keep,u)
    clean = original.index_select(0,direct)
    require(tensor_digest(full.index_select(0,direct))==tensor_digest(clean) and
            tensor_digest(full.index_select(0,keep))==tensor_digest(u),"direct and outside rows")
    chosen = full.index_select(0,core)
    valid = torch.zeros(len(full),device=core.device,dtype=torch.bool)
    valid[keep] = True
    rows = torch.where(valid[core,None],alternate[core],original[core])
    require(tensor_digest(chosen)==tensor_digest(rows),"fixed selector")
    return (u,full,chosen),dict(exposed=tensor_digest(u),fixed=tensor_digest(clean),
                full=tensor_digest(full),chosen=tensor_digest(chosen))


def question(host,model,pixels,ref,query,q,entry,trials,first,fp,ledger,store):
    ad = model=="ad"
    lm = host.lm
    device = host.device
    s,rid = entry["support"],entry["ref"]
    require(lm.prefix==q["prefix"] and q["kind"]=="binary" and
            tensor_digest(pixels[0])==entry["ref_pixels"] and tensor_digest(query[0])==entry["query_pixels"],
            "M7 input")
    ids = host.ids(q["body"]) if ad else lm.ids_for(lm.template(q["body"]),[576,576])
    pos = lm.positions(ids,host.grid(2) if ad else grid(host.device))
    reference,variants,trace = vision.encode(host,pixels,query,ad,trials[0]["truth"],[d["placebo"] for d in trials])
    ledger.add(**trace["counts"])
    reference = reference if ad else ref
    whole = torch.arange(576,device=device)
    pooled,anchors = signals.pool_reference(reference,(24,24),4,4)
    chosen = torch.tensor(entry["query_cells"],device=device)
    require(tensor_digest(reference)==entry["ref_z_sha"] and tensor_digest(pooled)==entry["row_hashes"][0] and
            anchors.tolist()==entry["ref_anchors"],"reference changed")
    earlier = {}
    certificates = []
    for trial,arms in zip(trials,variants,strict=True):
        peer = trial["peer"]
        keep = torch.tensor(trial["readable"],device=device)
        other = torch.ones(576,device=device,dtype=torch.bool)
        other[keep] = False
        direct = whole[other]
        require(trial["support_id"]==rid and tensor_digest(arms["a"])==entry["query_sha"],"stock")
        links = {}
        for a in ARMS:
            values,doc = merge(arms["a"],arms[a],keep,direct,chosen)
            links[a] = dict(rows=doc,answers={})
            for route,value,idx in zip(ROUTES,values,(keep,whole,chosen),strict=True):
                r,ri = (pooled,anchors) if route=="k" else (reference,whole)
                inp = r,ri,value,idx,{}
                rows = inc_native.identity(inp)
                packed,sel = packed_input(host,q,ids,pos,inp,dict(row_hashes=rows,support=s,support_view_id=rid))
                if a=="a" and route=="k":
                    require(rows==entry["row_hashes"],"M7 rows")
                sig = tuple(sel[k] for k in ("template_sha256","pos_sha256","embeds_sha256"))
                parent = earlier.get(sig)
                key = [peer,route,a,q["question_id"]]
                canonical = not peer and (route=="u" or a=="a")
                if parent:
                    require(parent[1]==rows,"alias collision")
                    source = "alias"
                elif canonical:
                    source = "replay" if first else "reuse"
                else:
                    source = "new"
                earlier.setdefault(sig,(key,rows))
                links[a]["answers"][route] = dict(origin=source,selection=sel,alias=parent[0] if parent else None)
                ledger.add(**{source:1})
                if source in ("reuse","alias"):
                    continue
                row = answer_record(lm,packed,q,sel,a,s)
                require(row["answer"]["decode_ok"],"decode")
                row.update(test="inc-restore",arm=route,model=model,fingerprint=fp,origin=source,peer=peer)
                store.put(tuple(key),row)
                ledger.add(generations=1,tokens=row["answer"]["steps"])
        certificates.append(dict(peer=peer,arms=links))
    return dict(ref=rid,ref_z=entry["ref_z_sha"],ref_pixels=entry["ref_pixels"],query_pixels=entry["query_pixels"],
                m7=entry["row_sha"],trace=trace,trials=certificates)


@torch.no_grad()
def run(source,pairs,model,support):
    from .qwen import QwenHost
    from .adcopilot import ADHost
    out = run_dir()
    root = out.parents[2]
    require(__debug__ and source==root/"dataset" and out.parent==root/"work/restore01"
            and pairs.resolve()==out/"pairs.json","private shard")
    sample = Sample(source)
    require(sample.manifest_sha256==X_MANIFEST and len(sample.pairs)==360,"X only")
    trials = design.index(root)
    batch = selected(sample,pairs)
    endpoints,_ = b8.index(root)
    proof = out/"provenance/restore.json"
    cert = Store(out/"provenance/items.jsonl")
    store = Store(out/"answers/restore.jsonl")
    require(not any(p.exists() for p in (proof,store.path,cert.path)),"new shard")
    write_json(proof,header(source,pairs,support,model))
    fp = digest(proof)
    ledger = Ledger("inc-restore",run=out,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(batch)):
        ad = model=="ad"
        host = ADHost() if ad else QwenHost()
        require(host.lm.text.config._attn_implementation=="sdpa","attention")
        left = Counter(p["support"][support] for p in batch)
        cache = {}
        for j,p in enumerate(batch):
            rid = p["support"][support]
            docs = trials[p["pair_id"],support]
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
                data = question(host,model,pixels,ref,query,q,entry,docs,j==0,fp,ledger,store)
                cert.put((v,),dict(view_id=v,pair_id=p["pair_id"],role=role,image=item["image_sha256"],
                    model=model,support=support,fingerprint=fp,**data))
                ledger.add(queries=1,tests=len(docs)*len(ROUTES)*len(ARMS))
            left[rid]-=1
            if not left[rid]:
                del cache[rid]
            progress(f"S10 {model} {support} {j+1}/{len(batch)} {len(store.keys)}")
        require(not cache and len(cert.keys)==2*len(batch),"coverage")
        ledger.notes(answers=digest(store.path),certificates=digest(cert.path),n=len(store.keys))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--support",choices=("R1","R2"),required=True)
    p.add_argument("--model",choices=MODELS,required=True)
    run(**vars(p.parse_args()))
