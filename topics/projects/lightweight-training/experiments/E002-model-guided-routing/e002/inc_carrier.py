"""A10 paired transplant. Binary questions only, diagnostic counterfactuals.

V, N, T are the matched visible and normal views and the next independent
normal from the same product and camera. For a 2-letter mode XY, X supplies
exactly the same 12 physical cells, Y the other 564. Lowercase short modes
read those 12 cells only. The symbol B selects a mask, never image content.
All questions share one binary prompt. Never evaluate a mixed input as if
the label of its core owner were a ground truth for the hybrid.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch

from . import inc_context, inc_native, inc_surround
from .cohort import Sample, view_key
from .config import EXP, digest, run_dir
from .images import load
from .inc_surround import require
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger, progress, stage, tensor_digest, write_json

MASKS = ("V","N","B")
REFS = ("pool","full")
PURE = ("VV","NN","TT")
OTHER = ("VN","NV","VT","TV","NT","TN","v","n")
DESIGN = tuple((ref,kind,mode) for ref in REFS for kind in ("all",*MASKS)
               for mode in (PURE if kind=="all" else OTHER))


def neighbors(rows):
    strata=defaultdict(list)
    for p in rows:
        strata[p["product"],p["camera"]].append(p["pair_id"])
    mapping={}
    for ids in strata.values():
        ids.sort()
        require(len(ids)>=3 and len(set(ids))==len(ids),"not enough independent donors")
        for j,uid in enumerate(ids):
            mapping[uid]=(ids[(j+1)%len(ids)],ids[j-1])
    require(len(rows)==len(mapping),"duplicate pair")
    return mapping


def sources(lookup,index,pid,support):
    T,B=index[pid]
    base=lookup[pid]
    sid=base["support"][support]
    for key in (T,B):
        row=lookup[key]
        require((row["product"],row["camera"],row["support"][support])==
                (base["product"],base["camera"],sid),"mismatched donor")
    members=dict(V=base["visible"],N=base["normal"],T=lookup[T]["normal"],B=lookup[B]["visible"])
    require(len({v["group_id"] for v in members.values()})==4,"same physical source")
    require(sid not in {v["view_id"] for v in members.values()},"support entered the transplant")
    return {k:v["view_id"] for k,v in members.items()}


def native_endpoint(mask,mode,ref):
    if mode in PURE:
        return "pp."+ref
    if (mask,mode) in (("V","v"),("N","n")):
        return "core12."+ref
    return None


def construct(z,mode,core):
    """One dense sequence, or a true sparse subsequence, never reordered."""
    a=mode[0].upper()
    if len(mode)==1:
        return z[a].index_select(0,core),core
    if mode not in PURE:
        out=z[mode[1]].index_copy(0,core,z[a].index_select(0,core))
    else:
        out=z[a]
    return out,torch.arange(576,dtype=torch.long,device=out.device)


def metadata(src,split,cache,sup):
    files=["pilot.json"]+["e002/"+x+".py" for x in (
        "inc_carrier","inc_surround","inc_context","inc_native","inc_routes","inc_rank","signals",
        "lm","main_table","qwen","cohort")]
    return dict(support=sup,source=str(src),pairs_sha=digest(split),cache=str(cache),
                manifest=digest(src/"data/MANIFEST.sha256"),masks=list(MASKS),design=list(map(list,DESIGN)),
                prior=inc_surround.AUDIT,identity=inc_surround.CORNERS,
                files={f:digest(EXP/f) for f in files})


def inputs(sample,host,cache,ledger,sup,views,sid,ref):
    signals,questions,traces={},{},{}
    for k,view in views.items():
        item=sample.items[view]
        q,=[q for q in sample.questions_of(view) if q["kind"]=="binary"]
        fp=cache/("features" if sup=="R1" else "features-r2")/"qwen"/(view_key(view)+".pt")
        require(fp.is_file(),"need the accepted Y cache")
        x,actual=inc_native.load_query(host,sample,item,sup,ref,sid,ledger,cache)
        require(actual==fp,"foreign cache")
        signals[k]=x
        questions[k]=q
        traces[k]=dict(view_id=view,sha256=digest(fp))
    for field in ("body","prompt","max_new_tokens","product","camera"):
        require(len({q[field] for q in questions.values()})==1,"mismatched binary prompt")
    return signals,questions,traces


def emit_pair(host,pid,sup,ref,sid,signals,questions,traces,parents,replay,store,fp,ledger):
    variant="r2" if sup=="R2" else "base"
    lm=host.lm
    ids=lm.ids_for(lm.template(questions["V"]["body"]),[576,576])
    pos=lm.positions(ids,grid(host.device))
    template=tensor_digest(ids)
    z={k:v["z"] for k,v in signals.items()}
    masks={k:inc_context.context_rows("core12",signals[k],"unused") for k in MASKS}
    require(all(t.numel()==12 and bool((t.diff()>0).all()) for t in masks.values()),"wrong mask")
    references={m:inc_context.route("full."+m,signals["V"],ref["z"],"unused")[:2] for m in REFS}
    reused={}
    for rm,mask,mode in DESIGN:
        key=(pid,rm,mask,mode)
        if store.has(*key):
            continue
        q=questions[mode[0].upper()]
        v,vi=construct(z,mode,masks.get(mask))
        a,ai=references[rm]
        pack=(a,ai,v,vi,{})
        packed=inc_native.assemble(host,q,ids,pos,pack)
        hashes=inc_native.identity(pack)
        sel=dict(inputs=traces,support=sup,support_view_id=sid,mask=mask,mode=mode,
                 reference=rm,row_hashes=hashes,template_sha256=template,
                 core=masks[mask].tolist() if mask!="all" else None,pos_sha256=tensor_digest(packed.pos),
                 endpoint=int(packed.pos.max()))
        label=native_endpoint(mask,mode,rm)
        dup_key=q["question_id"],tuple(hashes),sel["pos_sha256"]
        prior=link=None
        if label is not None:
            prior,link=parents[label,q["question_id"]]
            old=prior["selection"]
            require(all(sel[k]==old[k] for k in ("support","support_view_id","row_hashes","template_sha256",
                                                "pos_sha256")),"A8 drift")
        duplicate=None
        if prior is not None and not replay:
            row={k:v for k,v in prior.items() if k not in ("key","status")}
            row.update(seconds=0.,reused_from=prior["key"])
            ledger.add(reused=1)
        elif prior is None and dup_key in reused:
            duplicate,orig=reused[dup_key]
            row={k:v for k,v in orig.items() if k not in ("key","status","reused_from")}
            row["seconds"]=0.
            ledger.add(duplicate=1)
        else:
            row=answer_record(lm,packed,q,sel,variant,sup)
            require(row["answer"]["decode_ok"],"wrong decode positions")
            if prior is not None:
                require(inc_native.same(row,prior),"A8 replay mismatch")
                ledger.add(replays=1)
            ledger.add(generations=1,generated_tokens=row["answer"]["steps"])
        row.update(arm=".".join((rm,mask,mode)),target_id=pid,test="inc-carrier",fingerprint=fp,
                   selection=sel,parent=link,replay=prior is not None and replay,
                   duplicate=duplicate,mixed=mode not in PURE and len(mode)==2)
        store.put(key,row)
        reused.setdefault(dup_key,(key,row))
        ledger.add(records=1)


@torch.no_grad()
def run(args):
    from .qwen import QwenHost
    shard=run_dir()
    src=args.source.resolve(strict=True)
    split=args.pairs.resolve(strict=True)
    cache=args.cache.resolve(strict=True)
    root=src.parent
    require(shard.parents[1]==root/"work" and split==shard/"pairs.json" and cache==root/"cache"
            and src==root/"dataset","wrong directory")
    sample=Sample(src)
    subset=json.loads(split.read_text())
    lookup={p["pair_id"]:p for p in sample.pairs}
    index=neighbors(sample.pairs)
    require(len(subset)==len(set(subset))>0 and set(subset)<=lookup.keys() and len(index)==720,"wrong cohort")
    sup=args.support
    prior_ids=set(subset)|{index[k][0] for k in subset}
    old=inc_surround.parents(root,sup,prior_ids,sample.manifest_sha256)
    meta=metadata(src,split,cache,sup)
    record=shard/"provenance/carrier.json"
    if record.exists():
        require(json.loads(record.read_text())==meta,"configuration changed")
    write_json(record,meta)
    fp=digest(record)
    path=shard/"answers/carrier.jsonl"
    store=Store(path)
    expected=[(k,*z) for k in subset for z in DESIGN]
    for j,row in enumerate(store.all()):
        require(row["status"]=="passed" and row["fingerprint"]==fp
                and tuple(row["key"])==expected[j],"foreign/failed or misordered record")
    ledger=Ledger("inc-carrier",run=shard,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(subset),previous=len(store.keys)):
        host=QwenHost()
        for j,pid in enumerate(subset):
            sid=lookup[pid]["support"][sup]
            ref=host.features(*load(sample.support_image(sid),host.device))
            ledger.add(ref_vision=1)
            views=sources(lookup,index,pid,sup)
            sig,q,traces=inputs(sample,host,cache,ledger,sup,views,sid,ref)
            emit_pair(host,pid,sup,ref,sid,sig,q,traces,old,j==0,store,fp,ledger)
            progress(f"{j+1}/{len(subset)} {pid} {len(store.keys)}/{len(expected)} answers",run=shard)
        require(store.keys==set(expected),"incomplete")
        ledger.notes(expected=len(expected),answers_sha=digest(path),replay_pair=subset[0])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ("source","pairs","cache"):
        parser.add_argument("--"+flag,required=True,type=Path)
    parser.add_argument("--support",choices=("R1","R2"),required=True)
    run(parser.parse_args())
