"""S7. Fixed shape H25--31 post-selection queries.

Compute at most 12 active local windows, padding with isolated 64-row blocks to
make the matrix shapes independent of the query. Drop all padding before H32.
All 672-square inputs, H16/24 decisions and LLM coordinates are unchanged.
"""
import argparse
import json
from pathlib import Path

import torch

from . import inc_crop as crop, inc_window_tail as tail
from .cohort import Sample
from .config import digest,run_dir
from .images import load
from .inc_cascade import X_MANIFEST
from .inc_native import identity
from .records import Store
from .runlog import Ledger,progress,stage,tensor_digest,write_json


ROUTE="core12.pool"
W=12
H=W*64


def local(host,state,cells,counters,filler=None):
    """Pad on the right in window order, *not* on the raster grid."""
    device=state.order.device
    slots=host.inverse.index_select(0,cells)
    windows=torch.unique(slots//16,sorted=True)
    assert cells.numel()==12 and 1<=len(windows)<=W
    rows=(windows[:,None]*64+torch.arange(64,device=device)).flatten()
    offsets=rows[::4]//4
    order=state.order.index_select(0,offsets)
    selected=16*torch.searchsorted(windows,slots//16)+slots%16
    assert torch.equal(order.index_select(0,selected),cells)
    n=len(rows)
    x=state.h24.index_select(0,order).reshape(n,-1)
    assert x.shape==(n,1280)
    if n<H:
        extra=x.new_zeros(H-n,1280) if filler is None else filler.reshape(-1,1280)[:H-n]
        assert extra.shape==(H-n,1280) and extra.dtype==x.dtype
        x=torch.cat((x,extra))
    pos=tuple(t.index_select(0,rows) for t in state.position)
    padded=tuple(torch.cat((p,p.new_full((H-n,p.size(1)),v))) for p,v in zip(pos,(1.,0.),strict=True))
    local_cu=torch.arange(0,H+1,64,device=device,dtype=torch.int32)
    h31=tail._blocks(host.vi,x,25,31,None,local_cu,padded,counters)
    assert h31.shape==(H,1280) and h31.dtype==torch.bfloat16
    return tail._Local(cells,windows,rows,selected,pos,h31[:n])


@torch.no_grad()
def supported(host,state,cells,reference):
    """Inference-only path with no dense audit or sparse alternative."""
    active=local(host,state,cells,[])
    return tail._fill(host,state,active,reference["h31"],[])[0]


def witnessed(host,state,cells,ref,first):
    """Return both queried paths and evidence of the actual final K/V inputs."""
    traces={k:[] for k in ("local","sparse","support","filler")}
    p=local(host,state,cells,traces["local"])
    if first:
        alt=local(host,state,cells,traces["filler"],ref["h24"])
        assert torch.equal(p.h31,alt.h31)
    small=tail._finish(host.vi,p.h31,p.position,p.selected,traces["sparse"])
    z,mix=tail._fill(host,state,p,ref["h31"],traces["support"])
    hashes=tail._hashes(cells=cells,rows=p.rows,selected=p.selected,h31=p.h31,
        cos=p.position[0],sin=p.position[1],support_h31=ref["h31"],mixed_h31=mix,
        sparse=small,support=z)
    assert all(torch.isfinite(x).all() for x in (small,z,mix))
    info=dict(cells=cells.tolist(),windows=p.windows.tolist(),n_windows=len(p.windows),
              filler=first,padded=H-len(p.rows),traces=traces,hashes=hashes)
    return tail.Tail(small,z,p,mix,info)


def history(root,manifest,s,hashes):
    if manifest!=X_MANIFEST:
        return {}
    from .inc_cascade_check import load as read_json
    from .inc_fuse import read,sha

    meta=read_json(root/"summary/crop/audit.json",hashes)
    assert meta["manifest"]==manifest
    old={}
    for name,sig in meta["inputs"].items():
        src=Path(name)
        if src.name!="crop-items.jsonl" or not src.parents[1].name.startswith("crop"+s+"-"):
            continue
        assert src.parents[2]==root/"work/crop01"
        raw=read(src,hashes)
        assert sha(raw)==sig
        for z in map(json.loads,raw.splitlines()):
            assert z["support"]==s and z["view_id"] not in old
            old[z["view_id"]]=z["layouts"][ROUTE]
    assert len(old)==720
    return old


def origin(rows,previous):
    out={}
    for i,a in enumerate(crop.ARMS):
        out[a]=next(t for t in crop.ARMS[:i+1] if rows[t]==rows[a])
        if previous and a!="original" and out[a]==a:
            out[a]=next(("prior-"+m for m,v in previous["rows"].items() if v==rows[a]),a)
    return out


@torch.no_grad()
def query(host,pixels,ref,previous,first):
    state=tail.begin(host,pixels)
    layers,geometry=crop.prefix(state,ref)
    cells=crop.indices(ROUTE,layers)
    result=witnessed(host,state,cells,ref,first)
    # Independent complete forward and audit-only paths.
    full=host.features(*pixels,taps=(16,24,31))
    control,check=tail.audit(host,state,result,full)
    vals=dict(sparse=result.sparse,support=result.support,control=control,original=full["z"].index_select(0,cells))
    r,ri=crop.signals.pool_reference(ref["z"],(24,24),4,4)
    inputs={a:(r,ri,vals[a],cells,None) for a in crop.ARMS}
    rows={k:identity(v) for k,v in inputs.items()}
    if previous:
        assert previous["cells"]==cells.tolist() and previous["rows"]["original"]==rows["original"]
    proof=dict(tail=result.info,check=check,rows=rows,same=origin(rows,previous),
               anchors=ri.tolist(),cells=cells.tolist())
    info=dict(prefix=state.info,layouts={ROUTE:proof},pixels_sha256=tensor_digest(pixels[0]),
              geometry=geometry,vote=crop.plurality([geometry[k]["quadrant"] for k in crop.ORDER]),
              feature_hashes={k:tensor_digest(v) for k,v in full.items()},
              layers={k:{a:tensor_digest(f[a]) for a in crop.TAGS} for k,f in layers.items()})
    return {ROUTE:inputs},info


def provenance(root,sample,s,pairs,history_inputs):
    return dict(schema="inc-pad/1",source=str(sample.run),manifest=sample.manifest_sha256,input=digest(pairs),
                module=digest(__file__),tail=digest(tail.__file__),crop=digest(crop.__file__),support=s,
                route=ROUTE,modes=list(crop.ARMS),width=W,inputs=history_inputs,
                short=digest(root/"summary/short/audit.json"))


@torch.no_grad()
def run(source,pairs,support):
    from .qwen import QwenHost

    out=run_dir()
    root=out.parents[2]
    assert source==root/"dataset" and pairs.resolve()==out/"pairs.json"
    sample=Sample(source)
    ids=json.loads(pairs.read_bytes())
    by={p["pair_id"]:p for p in sample.pairs}
    assert len(set(ids))==len(ids)>0 and set(ids)<=by.keys()
    proof=out/"provenance/pad.json"
    hashes={}
    old=history(root,sample.manifest_sha256,support,hashes)
    write_json(proof,provenance(root,sample,support,pairs,hashes))
    fp=digest(proof)
    ledger=Ledger("inc-pad",run=out,extra=dict(fingerprint=fp))
    answers=Store(out/"answers/pad.jsonl")
    cert=Store(out/"provenance/items.jsonl")
    assert not answers.keys and not cert.keys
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
                layouts,info=query(host,pixels,ref,old.get(view),j==0)
                cert.put((view,),dict(pair_id=pid,view_id=view,support=support,role=role,fingerprint=fp,
                          support_view=rid,ref=signatures,image=item["image_sha256"],**info))
                ledger.add(prefixes=1,full_audits=1)
                for q in sample.questions_of(view):
                    assert q["prefix"]==host.lm.prefix
                    crop.read_out(host,q,support,layouts,info["layouts"],j==0,fp,answers,ledger)
            if j%10==0:
                progress(f"pad {support} {j+1}/{len(ids)}")
        ledger.notes(certificates=digest(cert.path),sha=digest(answers.path),rows=len(answers.keys))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--support",choices=crop.SUPPORTS,required=True)
    run(**vars(p.parse_args()))
