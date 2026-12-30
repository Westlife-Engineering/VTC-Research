"""V1. Read the same U after swapping first-global-block senders inside a single tower.

The command-line support is the C2 geometry anchor. Both one-shot supports
are evaluated on exactly the same query vectors, including in the AD model.
"""
import argparse
import json
from pathlib import Path

import torch

from . import inc_sender_input as data,inc_sender_vision as vi
from . import inc_decode_path as c2,inc_native,inc_subspace as b8
from .inc_resume import history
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

RECEIVERS = data.RECEIVERS
SUPPORTS = data.SUPPORTS
MODELS = data.MODELS
FILES = sorted(set(["e002/inc_resume.py"]+c2.FILES+["e002/"+k+".py" for k in
    ("inc_sender","inc_sender_input","inc_sender_vision","inc_regrid_vision","inc_restore_check",
     "inc_cascade_check","inc_gain_check","inc_isolate_check","inc_account")]))


def header(source,pairs,s,model,files=None):
    return dict(schema="V1-v1",manifest=X_MANIFEST,model=model,anchor=s,source=str(source),pairs=digest(pairs),
                sender=digest(history(source.parent)/"summary/sender-input/audit.json"),receivers=RECEIVERS,
                supports=list(SUPPORTS),arms=[list(a) for r in RECEIVERS for a in edits(r)],
                parent=c2.header(history(source.parent)/"dataset",pairs,s,model,files),
                files={k:digest(EXP/k) if files is None else files[k] for k in FILES})


def edits(r):
    yield r,r,"a","a"
    for d in RECEIVERS:
        if d!=r:
            for g in ("t","p"):
                for k in ("k","v","kv"):
                    yield r,d,g,k


def references(host,sample,model,pair,query,stock,px,z,s,ledger):
    """Restore a second full input arrangement for AD, checking query separability."""
    ad = model=="ad"
    refs,trace = {},{}
    for a in SUPPORTS:
        rid = pair["support"][a]
        img = px if a==s else load(sample.support_image(rid),host.device)
        if ad and a==s:
            tensor = z
        elif ad:
            both = host.pair(img[0],query[0],taps=())
            require(torch.equal(both["qry"]["z"],stock),"AD query depends on reference")
            tensor = both["ref"]["z"].clone()
            ledger.add(second_pair=1)
        else:
            tensor = host.features(*img,taps=())["z"]
            ledger.add(single_ref=1)
        refs[a] = tensor
        trace[a] = dict(ref=rid,pixels=tensor_digest(img[0]),z=tensor_digest(tensor))
    return refs,trace


def output(host,m,q,r,i,refs,cells,stocks,variants,trace,prior,first,fp,ledger,store):
    """For each receiver, both readers use identical rows and actual absolute positions."""
    lm = host.lm
    ad = m=="ad"
    require(q["prefix"]==lm.prefix and q["kind"]=="binary","question")
    ids = host.ids(q["body"]) if ad else lm.ids_for(lm.template(q["body"]),[576,576])
    pos = lm.positions(ids,host.grid(2) if ad else grid(host.device))
    ri = torch.arange(576,device=host.device)
    links,done = {},{}
    for key in edits(r):
        _,d,g,k = key
        tag = "".join(key)
        original = r==d
        tensor = stocks[r] if original else variants[key]
        signal = trace["stocks"][r] if original else trace["variants"][tag]
        require(tensor_digest(tensor)==signal["z"],"merger output")
        active = tensor.index_select(0,cells)
        require(tensor_digest(active)==signal["u"],"selected U raster")
        links[tag] = dict(z=signal["z"],u=signal["u"],results={})
        for s in SUPPORTS:
            endpoint = prior[i,m,s,r]
            parent = endpoint["parent"] if original else None
            ref = refs[s]
            inp = ref,ri,active,cells,{}
            info = dict(support=s,support_view_id=trace["supports"][s]["ref"],row_hashes=inc_native.identity(inp))
            pack,sel = packed_input(host,q,ids,pos,inp,info)
            require(sel["row_hashes"][3]==endpoint["vi"] and endpoint["view_id"]==q["view_id"] and
                    torch.equal(pack.embeds[0].index_select(0,pack.query_rows),active) and
                    torch.equal(pack.embeds[0].index_select(0,pack.ref_rows),ref),"wrong readout")
            sig = tuple(sel[t] for t in ("template_sha256","pos_sha256","embeds_sha256"))
            previous = done.get(sig)
            done.setdefault(sig,(tag,s,sel))
            if previous:
                require(previous[2]==sel,"embedding collision")
            if parent:
                require(parent["selection"]==sel and not previous,"natural readout drift")
            src = "alias" if previous else ("replay" if first else "reuse") if parent else "new"
            links[tag]["results"][s] = dict(selection=sel,origin=src,alias=list(previous[:2]) if previous else None)
            ledger.add(tests=1,**{src:1})
            if src in ("alias","reuse"):
                continue
            row = answer_record(lm,pack,q,sel,k,s)
            require(row["answer"]["decode_ok"],"decode")
            if parent:
                # lm.Answer.top is a tuple in memory. JSONL stores it as an array.
                saved = json.loads(json.dumps({t:row[t] for t in b8.KEEP},allow_nan=False))
                changes = [t for t in b8.KEEP if saved[t]!=parent["content"][t]]
                require(not changes, f"identity changed {changes}: {i} {m} {r} {s}")
            row.update(test="inc-sender",model=m,arm=tag,receiver=r,donor=d,region=g,origin=src,
                       partition=i,fingerprint=fp)
            store.put((i,r,d,g,k,s,q["question_id"]),row)
            ledger.add(generations=1,tokens=row["answer"]["steps"])
    return links


def one(host,sample,model,p,q,trial,prior,entries,first,fp,ledger,store):
    i,j = p["pair_id"],q["pair_id"]
    s = trial["support"]
    require(not trial["peer"] and trial["pair_id"]==i and s==c2.anchor(i),"partition")
    px = load(sample.support_image(p["support"][s]),host.device)
    views = data.receivers(p,q)
    images = {r:sample.items[v] for r,v in views.items()}
    queries = {r:load(sample.data/item["image"],host.device) for r,item in images.items()}
    z,stocks,variants,trace = vi.encode(host,px,queries,model=="ad",trial["truth"],trial["placebo"])
    ledger.add(**trace["counts"])
    refs,supports = references(host,sample,model,p,queries["V"],stocks["V"],px,z,s,ledger)
    trace["supports"] = supports
    cells = torch.tensor(trial["readable"],device=host.device)
    links = {}
    for r,v in views.items():
        for a in SUPPORTS:
            e = entries[model,a,v]
            require(e["query_pixels"]==trace["stocks"][r]["pixels"] and e["query_sha"]==trace["stocks"][r]["z"]
                and dict(ref=e["ref"],pixels=e["ref_pixels"],z=e["ref_z_sha"])==supports[a],"M7 binding")
        links[r] = output(host,model,sample.by_question[v+"::binary"],r,i,refs,cells,stocks,variants,trace,
                          prior,first,fp,ledger,store)
    return dict(model=model,pair_id=i,peer=j,anchor=s,views=views,
                images={r:item["image_sha256"] for r,item in images.items()},
                trace=trace,links=links,fingerprint=fp)


@torch.no_grad()
def run(source,pairs,model,support):
    from .qwen import QwenHost
    from .adcopilot import ADHost
    out = run_dir()
    root = out.parents[2]
    require(__debug__ and source==root/"dataset" and out.parent in (root/"work/sender01",root/"work/sender01b")
            and pairs.resolve()==out/"pairs.json","private shard")
    sample = Sample(source)
    require(sample.manifest_sha256==X_MANIFEST and len(sample.pairs)==360,"X only")
    graph = data.design.index(history(root))
    prior = data.index(history(root))
    entries,_ = b8.index(history(root))
    lookup = {p["pair_id"]:p for p in sample.pairs}
    nxt = data.cycle(lookup)
    batch = selected(sample,pairs)
    proof = out/"provenance/sender.json"
    cert = Store(out/"provenance/items.jsonl")
    store = Store(out/"answers/sender.jsonl")
    require(not any(p.exists() for p in (proof,store.path,cert.path)),"new shard")
    write_json(proof,header(source,pairs,support,model))
    fp = digest(proof)
    ledger = Ledger("inc-sender",run=out,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(batch)):
        host = ADHost() if model=="ad" else QwenHost()
        require(host.lm.text.config._attn_implementation=="sdpa","attention")
        for j,p in enumerate(batch):
            i = p["pair_id"]
            other = lookup[nxt[i]]
            trial = graph[i,support][0]
            info = one(host,sample,model,p,other,trial,prior,entries,j==0,fp,ledger,store)
            cert.put((i,),info)
            ledger.add(queries=3)
            progress(f"V1 {model} {support} {j+1}/{len(batch)} {len(store.keys)}")
        require(len(cert.keys)==len(batch) and ledger.counts["tests"]==78*len(batch),"coverage")
        ledger.notes(answers=digest(store.path),certificates=digest(cert.path),n=len(store.keys))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--support",choices=SUPPORTS,required=True)
    p.add_argument("--model",choices=MODELS,required=True)
    run(**vars(p.parse_args()))
