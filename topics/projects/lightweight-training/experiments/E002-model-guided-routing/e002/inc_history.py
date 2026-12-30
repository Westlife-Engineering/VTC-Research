"""O5. A full native reference can have different language histories, at fixed image rows.

Only the query rows access the alternate reference K/V. A bank is shared
between a visible item and its paired normal only when the physical prefix
is identical. Answering and input checks never use the other item's label.
"""
import argparse
import json
from pathlib import Path

import torch

from . import inc_camera_inputs as camera, inc_native, inc_source_swap as swap, inc_subspace as b8
from .cohort import Sample
from .config import EXP, run_dir, digest
from .images import load
from .inc_ablate import packed_input
from .inc_cascade import X_MANIFEST
from .inc_fuse import require
from .inc_relay import selected
from .inc_resume import history
from .main_table import answer_record, grid
from .records import Store
from .runlog import Ledger,progress,stage,tensor_digest,write_json

FILES = sorted(set(swap.FILES+b8.FILES+["e002/"+k+".py" for k in (
    "inc_history","inc_history_op","inc_camera_inputs","inc_resume","inc_cascade","inc_fuse")]))
ARMS = ("a","b","s","r")
MODES = ("same","shift")
SUP = {"R1":"ab","R2":"cd"}
PREVIOUS = {"a":"r1","c":"00","d":"01"}
LOCK = "9f6a9b589fdb63b89c7a3445a0743eef0297e1dd409c1591d2301341b729ea13"


def header(source,pairs,model,support,files=None):
    return dict(schema="O5-v1",manifest=X_MANIFEST,source=str(source),pairs=digest(pairs),model=model,support=support,
                normal=list(SUP[support]),arms=list(ARMS),layers=28,j5=LOCK,visual_rows=[576,576],
                changed_reader="query only",files={k:digest(EXP/k) if files is None else files[k] for k in FILES})


def j5(root,model,proof=None,wanted=None):
    """Read all natural endpoints from the one immutable full-raster J5 wave."""
    audit=root/"summary/source-swap/audit.json"
    require(digest(audit)==LOCK,"J5 audit drift")
    old=json.loads(audit.read_bytes())
    require(old["manifest"]==X_MANIFEST and old["source"]==str(root/"dataset") and old["n"]==360,"J5 scope")
    if proof is not None:
        proof[str(audit)]=LOCK
    result={}
    actual={model+"."+tag:k for k,tag in PREVIOUS.items()}
    for path,detail in old["shards"].items():
        if detail["model"]!=model:
            continue
        f=Path(path)
        require(f.resolve()==f and f.parents[3]==root/"work" and digest(f)==detail["sha256"],"J5 provenance")
        if proof is not None:
            proof[path]=detail["sha256"]
        with f.open("rb") as fin:
            for i,line in enumerate(fin,1):
                z=json.loads(line)
                qid=z["question_id"]
                if z["arm"] not in actual or (wanted is not None and qid not in wanted):
                    continue
                k=actual[z["arm"]]
                require((k,qid) not in result and z["key"]==[z["arm"],"base",qid] and
                    z["model"]==model and z["support"]==camera.SUP[k] and z["status"]=="passed" and
                    z["kind"]=="binary" and z["test"]=="inc-source-swap","J5 row")
                result[k,qid]=(z,dict(file=path,sha256=detail["sha256"],line=i,key=z["key"]))
    require(len(result)==3*(720 if wanted is None else len(wanted)),"J5 coverage")
    return result


def references(entries):
    refs={}
    for (m,s,_),e in entries.items():
        pair=e["ref_pixels"],e["ref_z_sha"]
        require(refs.setdefault((m,e["ref"]),pair)==pair,"M7 normal row hash")
    require(len(refs)==360,"M7 reference coverage")
    return refs


def full_inputs(host,sample,p,m,s,key,ref,original,entries,refs,ledger,known):
    """Recover both exact full prompts and compare all available parent records."""
    from . import inc_history_op as op
    ad=m=="ad"
    lm=host.lm
    ri=torch.arange(576,device=host.device)
    pix=load(sample.support_image(ref),host.device)
    psha=tensor_digest(pix[0])
    require(psha==refs[m,ref][0],"reference pixels")
    if not ad:
        r=host.features(*pix,taps=())["z"]
        ledger.add(single_ref=1)
    packets=[]
    for role,item in sample.sides(p):
        v=item["view_id"]
        qid=v+"::binary"
        q=sample.by_question[qid]
        entry=entries[m,s,v]
        img=load(sample.data/item["image"],host.device)
        require(entry["query_pixels"]==tensor_digest(img[0]) and q["prefix"]==lm.prefix and
                q["role"]==role and q["pair_id"]==p["pair_id"] and entry["ref"]==p["support"][s],"view")
        if ad:
            features=host.pair(pix[0],img[0],taps=())
            r,t=features["ref"]["z"],features["qry"]["z"]
            ids=host.ids(q["body"])
            pos=lm.positions(ids,host.grid(2))
            ledger.add(paired_tower=1)
        else:
            t=host.features(*img,taps=())["z"]
            ids=lm.ids_for(lm.template(q["body"]),[576,576])
            pos=lm.positions(ids,grid(host.device))
            ledger.add(single_query=1)
        inp=(r,ri,t,ri,dict(ref_anchors=ri.tolist(),query_cells=ri.tolist()))
        hashes=inc_native.identity(inp)
        require((hashes[0],hashes[2])==(refs[m,ref][1],entry["query_sha"]),"M7 raw features")
        info=dict(support=s,support_view_id=ref,query_pixels=entry["query_pixels"],ref_pixels=psha,
                  comparison="off" if ad else "absent",row_hashes=hashes)
        pack,sel=packed_input(host,q,ids,pos,inp,info)
        require(torch.equal(pack.embeds[0].index_select(0,pack.ref_rows),r) and
                torch.equal(pack.embeds[0].index_select(0,pack.query_rows),t),"packed rows")
        old,where=original.get((key,qid),(None,None))
        require((old is not None)==(key in known) and (old is None or old["selection"]==sel),"natural identity")
        packets.append((pack,sel,q,old,where))
    require(len(packets)==2 and op.prefix_sha(packets[0][0])==op.prefix_sha(packets[1][0]),"different normal prefix")
    return packets


def one(host,sample,p,m,s,mode,key,ref,original,entries,refs,store,ledger,first,fp):
    from . import inc_history_op as op
    require(op.ARMS==ARMS,"unexpected interventions")
    lm=host.lm
    packets=full_inputs(host,sample,p,m,s,key,ref,original,entries,refs,ledger,PREVIOUS)
    prefix=op.prefix_sha(packets[0][0])
    banks,answers={},{}
    for a in ARMS:
        bank,proof=op.capture(lm,packets[0][0],a,first)
        require(proof["prefix_sha"]==prefix,"bank belongs to a different prefix")
        banks[a]=proof
        ledger.add(captures=1)
        for pack,sel,q,old,where in packets:
            qid=q["question_id"]
            source=("replay" if first else "reuse") if a=="a" and old else "new"
            ledger.add(tests=1,**{source:1})
            receipt=None
            if source!="reuse":
                with op.deliver(lm,pack,a,bank,first) as receipt:
                    row=answer_record(lm,pack,q,sel,a,s)
                require(row["answer"]["decode_ok"] and receipt["live_sha"]==banks["a"]["bank_sha"] and
                        receipt["bank_sha"]==proof["bank_sha"] and receipt["steps"]==row["answer"]["steps"],
                        "wrong reference history")
                if source=="replay":
                    saved=json.loads(json.dumps({k:row[k] for k in b8.KEEP},allow_nan=False))
                    require(all(saved[k]==old[k] for k in b8.KEEP),"J5 replay")
                row.update(test="inc-history",model=m,arm=a,camera_mode=mode,source_key=key,origin=source,
                           fingerprint=fp)
                store.put((mode,a,qid),row)
                ledger.add(generations=1,tokens=row["answer"]["steps"])
            doc=answers.setdefault(qid,dict(selection=sel,parent=where,arms={}))
            doc["arms"][a]=dict(origin=source,receipt=receipt)
        del bank
    return dict(model=m,support=s,pair_id=p["pair_id"],ref_id=ref,camera_mode=mode,source_key=key,
                fingerprint=fp,banks=banks,answers=answers)


@torch.no_grad()
def run(source,pairs,model,support):
    from .adcopilot import ADHost
    from .qwen import QwenHost
    out=run_dir()
    root=out.parents[2]
    x=history(root)
    require(__debug__ and root!=x and source==root/"dataset" and out.parent.name in ("history01","history01b")
            and out.parent.parent==root/"work" and pairs.resolve()==out/"pairs.json","private child")
    sample=Sample(source)
    require(sample.manifest_sha256==X_MANIFEST and len(sample.pairs)==360,"X")
    batch=selected(sample,pairs)
    donors=camera.allocation(sample)
    entries,_=b8.index(x)
    refs=references(entries)
    qids={z["view_id"]+"::binary" for p in batch for _,z in sample.sides(p)}
    original=j5(x,model,wanted=qids)
    proof=out/"provenance/history.json"
    store=Store(out/"answers/history.jsonl")
    cert=Store(out/"provenance/items.jsonl")
    require(not any(f.exists() for f in (proof,store.path,cert.path)),"fresh only")
    write_json(proof,header(source,pairs,model,support))
    fp=digest(proof)
    ledger=Ledger("inc-history",run=out,extra=dict(fingerprint=fp))
    with stage(ledger,pairs=len(batch)):
        host=ADHost() if model=="ad" else QwenHost()
        require(host.lm.text.config._attn_implementation=="sdpa" and not torch.backends.cuda.matmul.allow_tf32,
                "SDPA configuration")
        for j,p in enumerate(batch):
            i=p["pair_id"]
            for mode,k in zip(MODES,SUP[support],strict=True):
                z=one(host,sample,p,model,support,mode,k,donors[i][k],original,entries,refs,store,ledger,j==0,fp)
                cert.put((i,mode),z)
            progress(f"O5 {model} {support} {j+1}/{len(batch)} {len(store.keys)}")
        require(ledger.counts["tests"]==16*len(batch) and ledger.counts["generations"]==len(store.keys) and
                len(cert.keys)==len(batch)*2,"ledger coverage")
        ledger.notes(certificates=digest(cert.path),answers=digest(store.path),n=len(store.keys))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=swap.MODELS,required=True)
    p.add_argument("--support",choices=tuple(SUP),required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--pairs",type=Path,required=True)
    run(**vars(p.parse_args()))
