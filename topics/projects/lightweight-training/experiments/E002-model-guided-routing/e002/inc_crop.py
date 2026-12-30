"""S5. Prune AFTER H24 at the visual attention-window boundary.

The routing decision uses the actual partial query and this request's single
normal reference. A separate whole-image replay is for checks and the rescat-
ter control only. All inference conditions reuse a single frozen Qwen host.
"""
import argparse
import json
from pathlib import Path

import torch

from . import inc_cascade as live, inc_context, inc_routes, signals
from .cohort import Sample
from .config import digest,run_dir
from .features import TAPS
from .images import load
from .inc_cheapgeo import ORDER,plurality
from .inc_native import assemble,identity
from .main_table import answer_record,grid
from .records import Store
from .runlog import Ledger,progress,stage,tensor_digest,write_json


SUPPORTS=("R1","R2")
ROUTES={"core12.pool":(4,12),"late24.avg64":(8,24)}
ARMS=("original","control","sparse","support")
TAGS=("dev","match_cell","match_sub","top5_cos","top5_pos")


def prefix(state,reference):
    layers,geometry={},{}
    for k,value in ((16,state.h16),(24,state.h24)):
        arrays,measured=live.measure(value,reference[f"h{k}"],k)
        layers[k]=arrays
        geometry.update(measured)
    return layers,geometry


def indices(route,layers):
    mode=route.split(".")[0]
    # Only the device, never merger content, is consulted by these selectors.
    x=dict(z=layers[24]["dev"],dev={TAPS.index(k):v["dev"] for k,v in layers.items()})
    if mode=="core12":
        idx=inc_context.context_rows(mode,x,None)
    else:
        assert mode=="late24"
        idx=inc_routes.select(mode,x,None)
    assert len(idx)==ROUTES[route][1] and (idx.diff()>0).all() and 0<=int(idx.min())<=int(idx.max())<576
    return idx


def aliases(values):
    """Reuse iff the actual packed values coincide. The template and coordinates are fixed here."""
    assert set(values)==set(ARMS)
    same={}
    for i,k in enumerate(ARMS):
        v=values[k]
        assert v.dtype==torch.bfloat16 and torch.isfinite(v).all()
        assert v.shape==values["original"].shape
        same[k]=next(j for j in ARMS[:i+1] if torch.equal(v.contiguous().view(torch.uint8),values[j].contiguous().view(torch.uint8)))
    return same


def query(host,pixels,ref):
    from . import inc_window_tail as wt

    state=wt.begin(host,pixels)
    layers,geometry=prefix(state,ref)
    selected={k:indices(k,layers) for k in ROUTES}
    candidates={k:wt.candidates(host,state,cells,ref["h31"]) for k,cells in selected.items()}

    # Neither the real full query nor the scorer exists on the candidate path above.
    full=host.features(*pixels,taps=(16,24,31))
    layouts={}
    proofs={}
    for name,cells in selected.items():
        t=candidates[name]
        control,check=wt.audit(host,state,t,full)
        vals=dict(sparse=t.sparse,support=t.support,control=control,original=full["z"].index_select(0,cells))
        same=aliases(vals)
        size=ROUTES[name][0]
        r,ri=signals.pool_reference(ref["z"],(24,24),size,size)
        inputs={a:(r,ri,vals[a],cells,None) for a in ARMS}
        proofs[name]=dict(tail=t.info,check=check,rows={k:identity(v) for k,v in inputs.items()},
                          same=same,anchors=ri.tolist(),cells=cells.tolist())
        layouts[name]=inputs
    info=dict(prefix=state.info,layouts=proofs,pixels_sha256=tensor_digest(pixels[0]),
              geometry=geometry,vote=plurality([geometry[k]["quadrant"] for k in ORDER]),
              feature_hashes={k:tensor_digest(v) for k,v in full.items()},
              layers={k:{a:tensor_digest(f[a]) for a in TAGS} for k,f in layers.items()})
    return layouts,info


def read_out(host,q,s,layouts,proof,first,fp,store,ledger):
    lm=host.lm
    ids=lm.ids_for(lm.template(q["body"]),[576,576])
    pos=lm.positions(ids,grid(host.device))
    variant="base" if s=="R1" else "r2"
    for route,options in layouts.items():
        data=proof[route]
        for k in ARMS:
            if data["same"][k]!=k or (k=="original" and not first):
                ledger.add(reuse=1)
                continue
            packed=assemble(host,q,ids,pos,options[k])
            sel=dict(support=s,query_cells=data["cells"],ref_anchors=data["anchors"],
                     row_hashes=data["rows"][k],template_sha256=tensor_digest(ids),
                     pos_sha256=tensor_digest(packed.pos))
            record=answer_record(lm,packed,q,sel,variant,s)
            assert record["answer"]["decode_ok"]
            record.update(arm=route,mode=k,fingerprint=fp,test="inc-crop")
            store.put((route,k,q["question_id"]),record)
            ledger.add(answers=1,replays=int(k=="original"),generated=record["answer"]["steps"])


@torch.no_grad()
def run(source,pairs,support):
    from .qwen import QwenHost
    from . import inc_window_tail as wt

    out=run_dir()
    source=source.resolve(strict=True)
    root=out.parents[2]
    assert source==root/"dataset" and pairs.resolve()==out/"pairs.json"
    sample=Sample(source)
    ids=json.loads(pairs.read_bytes())
    by={p["pair_id"]:p for p in sample.pairs}
    assert len(set(ids))==len(ids)>0 and set(ids)<=by.keys()
    proof=out/"provenance/crop.json"
    write_json(proof,dict(source=str(source),manifest=sample.manifest_sha256,input=digest(pairs),
                           module=digest(__file__),tail=digest(wt.__file__),support=support,routes=ROUTES,
                           modes=ARMS,short=digest(root/"summary/short/audit.json")))
    fp=digest(proof)
    ledger=Ledger("inc-crop",run=out,extra=dict(fingerprint=fp))
    store=Store(out/"answers/crop.jsonl")
    cert=Store(out/"provenance/crop-items.jsonl")
    assert not store.keys and not cert.keys
    with stage(ledger,pairs=len(ids)):
        host=QwenHost()
        cache={}
        for j,pid in enumerate(ids):
            pair=by[pid]
            rid=pair["support"][support]
            if rid not in cache:
                ref=host.features(*load(sample.support_image(rid),host.device),taps=(16,24,31))
                cache[rid]=(ref,{a:tensor_digest(t) for a,t in ref.items()})
                ledger.add(supports=1)
            ref,signatures=cache[rid]
            for role,item in sample.sides(pair):
                view=item["view_id"]
                pixels=load(sample.data/item["image"],host.device)
                layouts,info=query(host,pixels,ref)
                cert.put((view,),dict(pair_id=pid,view_id=view,support=support,role=role,fingerprint=fp,
                          support_view=rid,ref=signatures,image=item["image_sha256"],**info))
                ledger.add(prefixes=1,full_audits=1)
                for q in sample.questions_of(view):
                    assert q["prefix"]==host.lm.prefix
                    read_out(host,q,support,layouts,info["layouts"],j==0,fp,store,ledger)
            if j%10==0:
                progress(f"S5 {support} {j+1}/{len(ids)}")
        ledger.notes(certificates=digest(cert.path),sha=digest(store.path),rows=len(store.keys))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--support",choices=SUPPORTS,required=True)
    run(**vars(p.parse_args()))
