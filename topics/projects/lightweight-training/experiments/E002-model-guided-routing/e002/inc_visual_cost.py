"""S8. Single-image verification of the cost of cropping after H24.

Time visual routing and the same request through its binary answer, with
separate synchronized boundaries. No gate or early exit is involved.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import torch

from . import inc_hot as hot, inc_pad as pad, inc_crop as crop, inc_window_tail as tail
from .cohort import Sample
from .config import digest,load_pilot,run_dir
from .images import load
from .inc_native import identity
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

ARMS=("stock","dense","support","sparse")
WARM=8
REPS=3


def order(s,view,b):
    key=lambda a:sha256(f"S8/42/{view}/{s}/{b//2}/{a}".encode()).digest()
    return sorted(ARMS,key=key,reverse=bool(b%2))


def visual(host,cpu,ref,mode):
    """Separate stock tower, matched-prefix dense control and real padded deployments."""
    px=tuple(v.to(host.device) for v in cpu)
    if mode=="stock":
        z,layers,geometry=hot.live.query(host,px,ref,-float("inf"))
        return hot.build("all28",layers,z,ref),geometry
    # Build the query through the actual partial-vision path.
    state=tail.begin(host,px,record=False)
    layers,geometry=crop.prefix(state,ref)
    ids=crop.indices(pad.ROUTE,layers)
    if mode=="support":
        rows=pad.supported(host,state,ids,ref)
    elif mode=="sparse":
        local=pad.local(host,state,ids,[])
        rows=tail._finish(host.vi,local.h31,local.position,local.selected,[])
    else:
        assert mode=="dense"
        device=ids.device
        x=state.h24.index_select(0,state.order).reshape(2304,-1)
        cu=torch.arange(0,2305,64,device=device,dtype=torch.int32)
        dense=tail._blocks(host.vi,x,25,31,None,cu,state.position,[])
        rows=tail._finish(host.vi,dense,state.position,host.inverse.index_select(0,ids),[])
    assert torch.isfinite(rows).all()
    r,ri=crop.signals.pool_reference(ref["z"],(24,24),4,4)
    return (r,ri,rows,ids,None),geometry


def time_one(host,ref,cpu,question,a):
    start=hot.clock()
    layout,geometry=visual(host,cpu,ref,a)
    middle=hot.clock()
    answer,pos=hot.answer(host,layout,question)
    end=hot.clock()
    assert start<middle<end
    # Hashing and audit metadata excluded from both elapsed times.
    record=dict(rows=identity(layout),geometry=geometry,answer=answer,positions=tensor_digest(pos))
    return dict(arm=a,start=start,vision=middle-start,elapsed=end-start,response=record)


def build_ref(host,sample,rid):
    cpu=load(sample.support_image(rid))
    start=hot.clock()
    ref=host.features(*(x.to(host.device) for x in cpu),taps=(16,24,31))
    cost=hot.clock()-start
    return ref,dict(ns=cost,pixels=tensor_digest(cpu[0]),sizes={k:v.numel()*v.element_size() for k,v in ref.items()},
                    hashes={k:tensor_digest(v) for k,v in ref.items()})


@torch.no_grad()
def run(source,pairs,support):
    from .qwen import QwenHost
    out=run_dir()
    root=out.parents[2]
    assert source==root/"dataset" and pairs.resolve()==out/"pairs.json"
    sample=Sample(source)
    _,all_ids=hot.version(root)
    ids=json.loads(pairs.read_bytes())
    assert ids and len(set(ids))==len(ids) and set(ids)<=set(all_ids)
    by={p["pair_id"]:p for p in sample.pairs}
    meta=dict(schema="e002/visual-cost/1",arms=list(ARMS),warm=WARM,repeats=REPS,
              source=str(source),manifest=sample.manifest_sha256,module=digest(__file__),
              model=load_pilot()["revisions"]["qwen"],support=support,pairs=digest(pairs),
              answers=digest(root/"summary/pad/audit.json"),pid=os.getpid(),
              torch=str(torch.__version__),gpu=os.environ["CUDA_VISIBLE_DEVICES"])
    db=Store(out/"answers/visual-cost.jsonl")
    assert not db.keys
    ledger=Ledger("inc-visual-cost",run=out,extra=dict(support=support))
    with stage(ledger,pairs=len(ids)):
        host=QwenHost()
        assert host.lm.text.config._attn_implementation=="sdpa"
        meta.update(gpu_name=torch.cuda.get_device_name(),dtype="bfloat16",backend="sdpa",batch=1)
        refs={}
        records={}
        inputs=[]
        for pid in ids:
            p=by[pid]
            rid=p["support"][support]
            if rid not in refs:
                refs[rid],records[rid]=build_ref(host,sample,rid)
            for _,item in sample.sides(p):
                view=item["view_id"]
                inputs.append((pid,rid,view,item["image"]))
        meta["refs"]=records
        warm=[]
        for rep in range(WARM):
            pid,rid,view,path=inputs[rep%len(inputs)]
            cpu=load(sample.data/path)
            q=hot.requested(sample,view,host)["binary"]
            for a in order(support,view,rep):
                _=time_one(host,refs[rid],cpu,q,a)
                warm.append([rep,view,a])
        hot.clock()
        meta["warmups"]=warm
        proof=out/"provenance/visual-cost.json"
        write_json(proof,meta)
        fp=digest(proof)
        ledger.add(supports=len(refs),warmups=len(warm))
        for i,(pid,rid,view,path) in enumerate(inputs):
            cpu=load(sample.data/path)
            q=hot.requested(sample,view,host)["binary"]
            same={}
            timings=[]
            for rep in range(REPS):
                for a in order(support,view,rep):
                    rec=time_one(host,refs[rid],cpu,q,a)
                    assert same.setdefault(a,rec["response"])==rec["response"]
                    timings.append(dict(rep=rep,**rec))
            assert same["stock"]==same["dense"]
            db.put((support,view),dict(pid=pid,view=view,rid=rid,pixels=tensor_digest(cpu[0]),
                 fingerprint=fp,records=timings))
            ledger.add(queries=1,calls=len(timings))
            if i%10==0:
                progress(f"{i+1}/{len(inputs)} {support} visual cost")
        ledger.notes(sha=digest(db.path))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    p.add_argument("--support",choices=crop.SUPPORTS,required=True)
    run(**vars(p.parse_args()))
