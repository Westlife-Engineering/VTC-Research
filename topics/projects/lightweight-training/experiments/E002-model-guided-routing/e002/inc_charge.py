"""L10. Independently change the first image's merger rows and both comparison outputs.

Raw bit first. The second item's pixels and raw vectors never change. A zero
bit uses the donor's normal item. Swapped references are diagnostics only.
"""
import argparse
from pathlib import Path

import torch

from . import inc_charge_design as design, inc_ownership as l9, inc_native
from .cohort import Sample
from .config import AD_DIR, EXP, digest, load_pilot, run_dir
from .inc_ablate import packed_input
from .inc_relay import selected
from .inc_source_swap import require
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger,progress,stage,tensor_digest,write_json

FILES = l9.FILES + ["e002/inc_charge.py","e002/inc_charge_design.py"]
BITS = ("normal","visible")
SPECS = {"qwen":[[k,c] for c in ("00","11") for k in ("all28","global","full")],
         "ad":[["ad","00"],["ad","11"]]+[["paired",c] for c in ("00","01","10","11")]}


def metadata(sample, pairs, model, files=None):
    return dict(schema="e002/charge-v1",source=str(sample.run),manifest=sample.manifest_sha256,
                pairs_sha=digest(pairs),model=model,specs=SPECS[model],revisions=load_pilot()["revisions"],
                design=digest(sample.run.parent/"summary/charge-design/audit.json"),
                ad_source=digest(AD_DIR/"modeling_ad_copilot.py") if model=="ad" else None,
                files={k:files[k] if files else digest(EXP/k) for k in FILES})


def cross(ordinary, r, c):
    """Splice after the vision tower, before either sequence sees the language model."""
    _,raw,a=ordinary[r]["paired"]
    _,comparison,b=ordinary[c]["paired"]
    x,ri,y,qi,shape=raw
    u,_,v,_,_=comparison
    rr,qq=x,y
    if r!=c:
        require(torch.equal(y[:576],v[:576]) and not torch.equal(x[:576],u[:576])
                and not torch.equal(y[576:],v[576:]) and not torch.equal(x[576:],u[576:]),"ineffective input")
        rr=torch.cat([x[:576],u[576:]])
        qq=torch.cat([y[:576],v[576:]])
    require(torch.equal(rr[:576],x[:576]) and torch.equal(qq[:576],y[:576])
            and torch.equal(rr[576:],u[576:]) and torch.equal(qq[576:],v[576:]),"incorrect crossing")
    packed=rr,ri,qq,qi,shape
    info=dict(a,comparison_hashes=b["tower_comparison"],comparison_pixels=b["ref_pixels"],
              row_hashes=inc_native.identity(packed))
    require(info["row_hashes"][2]==b["row_hashes"][2],"wrong second slot")
    if r==c:
        require(info["row_hashes"]==a["row_hashes"],"natural endpoint")
    return packed,info


def combinations(host,model,refs,qry,ledger):
    normal=[]
    for ref in refs:
        normal.append({z[0]:z for z in l9.layouts(host,model,ref,qry,ledger)})
    for route,cell in SPECS[model]:
        r,c=map(int,cell)
        if route=="paired":
            inp,info=cross(normal,r,c)
        else:
            _,inp,base=normal[r][route]
            info=dict(base,comparison_pixels=None)
        yield route,cell,inp,info


def replay(host,q,ids,pos,inp,pack,sel,key,record,ledger):
    """Independently assemble the natural AD endpoints and rerun every first input."""
    route,cell,_,_=key
    if route=="paired":
        r,_,v,_,_=inp
        other=host.pack(q["body"],(r[:576],r[576:]),(v[:576],v[576:]))
    else:
        other=inc_native.assemble(host,q,ids,pos,inp)
    require(torch.equal(pack.pos,other.pos) and torch.equal(pack.embeds,other.embeds),"repacking")
    z=answer_record(host.lm,other,q,sel,cell,record["support"])
    require(l9.output(record)==l9.output(z),"replay")
    ledger.add(replays=1,replay_tokens=z["answer"]["steps"])
    return l9.output(z)


def one(host,model,q,receiver,donor,refs,qry,first,ledger,fp,store):
    ad=model=="ad"
    lm=host.lm
    require(q["prefix"]==lm.prefix and q["kind"]=="binary" and q["pair_id"]==receiver,"question")
    ids=host.ids(q["body"]) if ad else lm.ids_for(lm.template(q["body"]),[576,576])
    pos=lm.positions(ids,host.grid(2) if ad else grid(host.device))
    signs=set()
    for route,cell,inp,info in combinations(host,model,refs,qry,ledger):
        r,c=map(int,cell)
        source=lambda i:donor[BITS[i]]["view_id"]
        info.update(support="ED"[r],support_view_id=source(r),query_view_id=q["view_id"],
                    comparison_view_id=source(c) if route=="paired" else None,donor_id=donor["pair_id"])
        key=route,cell,q["question_id"],donor["pair_id"]
        pack,sel=packed_input(host,q,ids,pos,inp,info)
        sign=tuple(sel[k] for k in ("template_sha256","pos_sha256","embeds_sha256"))
        require(sign not in signs,"inert crossing")
        signs.add(sign)
        rec=answer_record(lm,pack,q,sel,cell,sel["support"])
        require(rec["answer"]["decode_ok"],"decode positions")
        again=replay(host,q,ids,pos,inp,pack,sel,key,rec,ledger) if first else None
        rec.update(test="inc-charge",arm=route,model=model,fingerprint=fp,donor_id=donor["pair_id"],
                   diagnostic=True,repeat=again)
        store.put(key,rec)
        ledger.add(records=1,generations=1,generated_tokens=rec["answer"]["steps"])


@torch.no_grad()
def run(source,pairs,model):
    from .qwen import QwenHost
    from .adcopilot import ADHost
    out=run_dir()
    require(__debug__ and source==out.parents[2]/"dataset" and pairs==out/"pairs.json","private W")
    sample=Sample(source)
    require(sample.manifest_sha256==design.MANIFEST,"W")
    trials,pixels,_=design.index(source.parent)
    group=selected(sample,pairs)
    lookup={p["pair_id"]:p for p in sample.pairs}
    meta=metadata(sample,pairs,model)
    path=out/"provenance/charge.json"
    require(not path.exists(),"private metadata")
    write_json(path,meta)
    fp=digest(path)
    store=Store(out/"answers/charge.jsonl")
    require(not store.keys,"fresh output")
    ledger=Ledger("inc-charge",run=out,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(group)):
        ad=model=="ad"
        host=ADHost() if ad else QwenHost()
        require(host.lm.text.config._attn_implementation=="sdpa" and
                (not ad or meta["ad_source"]==host.modeling_sha256),"host")
        def states(p):
            rows=[]
            for role in BITS:
                v=p[role]["view_id"]
                rows.append(l9.image_state(host,model,sample,v,pixels[v]))
                ledger.add(images=1,vision=int(not ad))
            return rows
        for i,p in enumerate(group):
            pid=p["pair_id"]
            queries=states(p)
            for j,d in enumerate(trials[pid]):
                donor=lookup[d]
                require(pid!=d and all(p[k]==donor[k] for k in ("product","camera")),"wrong crossing")
                refs=states(donor)
                for y,role in enumerate(BITS):
                    q=sample.by_question[p[role]["view_id"]+"::binary"]
                    one(host,model,q,pid,donor,refs,queries[y],i==j==0,ledger,fp,store)
            progress(f"{model} {i+1}/{len(group)} {len(store.keys)}",run=out)
        size=12*sum(len(trials[p["pair_id"]]) for p in group)
        require(len(store.keys)==size,"incomplete answers")
        ledger.notes(n=size,answers=digest(store.path))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--model",choices=tuple(SPECS),required=True)
    run(**vars(p.parse_args()))
