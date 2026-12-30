"""N10/S9. Compare the same readable raster when true or placebo windows are sealed.

This is a mask-dependent diagnostic. The model never receives the mask as text.
All queries and matched normal controls lose the same raster coordinates.
"""
import argparse
from pathlib import Path

import torch

from . import inc_gain as gain,inc_isolate_input as maps,inc_isolate_vision as vi
from . import inc_native,inc_rank,signals
from .cohort import Sample
from .config import EXP,digest,run_dir
from .images import load
from .inc_ablate import packed_input
from .inc_cascade import X_MANIFEST
from .inc_relay import selected
from .inc_source_swap import read,require
from .main_table import grid
from .records import Store
from .runlog import Ledger,progress,stage,tensor_digest,write_json

ROUTES={"ad":("ad",),"qwen":("all28","full")}
FILES=gain.FILES+["e002/inc_isolate_vision.py","e002/inc_isolate_input.py","e002/inc_isolate.py",
                 "e002/vision.py"]


def metadata(sample,pairs,model,support,files=None):
    folder=sample.run.parent/"summary"
    prior=folder/"shift-stats/audit.json"
    require(read(prior)["promote"] is False,"N10 reserved for N9 confirmation")
    return dict(schema="e002/isolate-v1",source=str(sample.run),manifest=sample.manifest_sha256,
                pairs=digest(pairs),model=model,support=support,arms=list(vi.ARMS),routes=list(ROUTES[model]),
                parent=gain.PARENTS[model][1],n9=digest(prior),maps=digest(folder/"isolate-input/audit.json"),
                files={k:files[k] if files else digest(EXP/k) for k in FILES})


def restricted(geom,keep):
    """Rank only inside U. The one-shot reference remains fully visible for matching."""
    use=torch.tensor(keep,dtype=torch.long)
    dev16,dev24,cos=[torch.tensor(geom[k],dtype=torch.float32)[use] for k in ("dev16","dev24","cos16")]
    rank=(inc_rank.stable_rank(dev16)*inc_rank.stable_rank(dev24)).sqrt()
    cells=sorted(use[signals.topk_stable(rank,12)].tolist())
    g=1.-cos
    score=g[signals.topk_stable(g,4)].double().mean().item()
    return cells,score


def layouts(ad,ref,arms,keep):
    device=ref["z"].device
    full=list(range(576))
    ri=torch.arange(576,device=device)
    if not ad:
        pools,anchors=signals.pool_reference(ref["z"],(24,24),4,4)
    for which in ("00",*vi.ARMS):
        active=arms["a" if which=="00" else which]
        visible=full if which=="00" else keep
        use=torch.tensor(visible,device=device)
        score=None
        if not ad:
            base,score,geo=gain.native_layouts(ref,active)
            if which=="00":
                chosen=base["all28"][3]
            else:
                cells,score=restricted(geo,visible)
                chosen=torch.tensor(cells,device=device)
            yield which,"all28",pools,anchors,active["z"][chosen],chosen,score,geo
        yield which,"ad" if ad else "full",ref["z"],ri,active["z"][use],use,score,None


def one(host,sample,trial,item,q,reference,old,fp,first,ledger,store,certificate,model):
    ad=model=="ad"
    ref_px,ref=reference
    rid=trial["support_id"]
    support=trial["support"]
    view=item["view_id"]
    require(q["prefix"]==host.lm.prefix and q["kind"]=="binary" and trial["eligible"] and
            trial["pair_id"]==q["pair_id"] and view==q["view_id"],"question alignment")
    qry=load(sample.data/item["image"],host.device)
    z,arms,trace=vi.encode(host,ref_px if ad else None,qry,ad,trial["truth"],trial["placebo"],ledger=ledger)
    if ad:
        ref=dict(z=z)
    inref,inquery=tensor_digest(ref_px[0]),tensor_digest(qry[0])
    frame=trace["hashes"]
    certificate.put((view,),dict(view_id=view,pair_id=q["pair_id"],ref=rid,model=model,support=support,
        ref_pixels=inref,query_pixels=inquery,ref_z=tensor_digest(ref["z"]),arms=frame,trace=trace,
        truth=trial["truth"],placebo=trial["placebo"],readable=trial["readable"],fingerprint=fp))
    lm=host.lm
    ids=host.ids(q["body"]) if ad else lm.ids_for(lm.template(q["body"]),[576,576])
    pos=lm.positions(ids,host.grid(2) if ad else grid(host.device))
    done={}
    for c,route,r,ri,v,qi,g16,geo in layouts(ad,ref,arms,trial["readable"]):
        inp=r,ri,v,qi,dict(ref_anchors=ri.tolist(),query_cells=qi.tolist())
        info=dict(support=support,support_view_id=rid,ref_pixels=inref,query_pixels=inquery,
                  comparison="off" if ad else "absent",row_hashes=inc_native.identity(inp),
                  g16=g16,geometry=geo)
        packed,sel=packed_input(host,q,ids,pos,inp,info)
        key=route,c,q["question_id"]
        rec=gain.answer(lm,packed,q,sel,key,first,old,done,ledger)
        rec.update(test="inc-isolate",model=model,fingerprint=fp)
        store.put(key,rec)
        ledger.add(records=1)


@torch.no_grad()
def run(source,pairs,model,support):
    from .qwen import QwenHost
    from .adcopilot import ADHost
    out=run_dir()
    require(__debug__ and source==out.parents[2]/"dataset" and pairs==out/"pairs.json","private output")
    sample=Sample(source)
    require(sample.manifest_sha256==X_MANIFEST,"X pool")
    data=selected(sample,pairs)
    trials=maps.index(source.parent)
    old=gain.parents(sample,support,model,
                     {i["view_id"]+"::binary" for p in data for _,i in sample.sides(p)})
    meta=out/"provenance/isolate.json"
    require(not meta.exists(),"private metadata")
    write_json(meta,metadata(sample,pairs,model,support))
    fp=digest(meta)
    store=Store(out/"answers/isolate.jsonl")
    certificate=Store(out/"provenance/separation.jsonl")
    require(not store.keys and not certificate.keys,"fresh output")
    ledger=Ledger("inc-isolate",run=out,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(data)):
        ad=model=="ad"
        host=ADHost() if ad else QwenHost()
        require(host.lm.text.config._attn_implementation=="sdpa","LM attention")
        cache={}
        for j,p in enumerate(data):
            rid=p["support"][support]
            trial=trials[p["pair_id"],support]
            require(trial["support_id"]==rid,"one-shot alignment")
            if rid not in cache:
                px=load(sample.support_image(rid),host.device)
                cache[rid]=px,None if ad else host.features(*px,taps=(16,24))
                ledger.add(single_support_tower=int(not ad))
            for _,item in sample.sides(p):
                q=sample.by_question[item["view_id"]+"::binary"]
                one(host,sample,trial,item,q,cache[rid],old,fp,j==0,ledger,store,certificate,model)
            progress(f"{model} {support} isolated {j+1}/{len(data)}",run=out)
        require(len(certificate.keys)==2*len(data) and
                len(store.keys)==12*len(data)*len(ROUTES[model]),"incomplete stage")
        ledger.notes(answers=digest(store.path),certificates=digest(certificate.path),n=len(store.keys))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--model",choices=tuple(ROUTES),required=True)
    p.add_argument("--support",choices=("R1","R2"),required=True)
    run(**vars(p.parse_args()))
