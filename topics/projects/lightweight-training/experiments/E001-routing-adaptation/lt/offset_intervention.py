"""A6d. Toggle three additive parts of a frozen adapter update before bfloat16 rounding."""
from __future__ import annotations
from collections import Counter
import gzip
import json
from pathlib import Path
import time

import torch

from .fit_probe import ARCHES
from .host import tensor_hash, slot_info, WIDTH, BF
from .learn import frozen_init,inputs,model_hash,question_record
from .locks import ROOT,digest
from .score_io import check,FIELDS
from .worker import dump,note

VERSION = "offset-v1"
MODES = ("none","shared","object","spatial","mean","center","shared_spatial","native")
BITS = dict(none=0, shared=1, object=2, spatial=4, mean=3, center=6, shared_spatial=5, native=7)


def coefficient(u,shared):
    """Single FP32 roundoff path per term, with direct paths for full and mean."""
    check(u.dtype==shared.dtype==torch.float32 and u.ndim==2 and u.size(0)>0 and
          shared.shape==u.shape[1:] and u.device==shared.device
          and torch.isfinite(shared).all() and torch.isfinite(u).all(),"finite template and update")
    m=u.mean(0)
    result=dict(none=torch.zeros_like(u),shared=shared.expand_as(u),object=(m-shared).expand_as(u),
                spatial=u-m,mean=m.expand_as(u),center=u-shared,shared_spatial=shared+(u-m),native=u)
    return m,result


def full_update(model, z):
    h=model.middle(model.down(z.float()).unsqueeze(0)).squeeze(0)
    return model.up(h)


def validate(c):
    a,base,k=c["arch"],c["offset_base"],c["k"]
    check(c["action"]=="eval" and c["offset_version"]==VERSION and c["offset_base"] in ("wide","div")
          and k in (16,64) and a in ARCHES and c["panels"]==["dev1","dev2"] and c["micro_eval"]==4
          and c["fields"]==list(FIELDS) and c["slots"]==[0] and c["ref_k"]==[16] and c["taps"]==[16]
          and (c["start"],c["stop"],c["stride"])==(0,None,1) and c["require_cache"] and c["deterministic"]
          and c["side"]==448 and c["seed"]==42 and c["routes"]==[base+"__"+m for m in MODES]
          and c["label"]==f"A6d-{k}-{base}-{a}" and c["adapter"]==f"a6d_{k}_{base}_{a}",
          "A6d setting")
    check(not any(c.get(v) for v in ("conditioning","feature","project","readout","pool","resolution",
                    "map_factor","key_access","scan_order","pixel_mirror","core_context","math_lm",
                    "vision_position","key_share","mass_base","distractors","pair_mode","swap",
                    "context_template","context_transfer","tile_views","receiver","rank_transport",
                    "bridge","fit_probe","selector","control","policy","budget","route_k","budgets")),
          "A6d adapter interference")
    path=Path(c["offset_path"])
    check(path==ROOT/"scores"/"a6-fit-offset"/(a+".pt") and digest(path)==c["offset_sha256"]
          and digest(path.parent/"summary.json")==c["offset_summary"],"frozen template")
    summary=json.loads((path.parent/"summary.json").read_bytes())
    item=summary["templates"][a]
    check(item["file_sha256"]==c["offset_sha256"] and item["tensor_sha256"]==c["offset_tensor"],
          "template receipt")
    shared=torch.load(path,map_location="cpu",weights_only=True)
    check(shared.dtype==torch.float32 and shared.shape==(WIDTH,) and torch.isfinite(shared).all()
          and tensor_hash(shared)==c["offset_tensor"],"template contents")
    d=Path(c["init"]).parent
    owner=json.loads((d/"config.json").read_bytes())
    result=json.loads((d/"result.json").read_bytes())
    check(d.parent==ROOT/"runs" and d.name in c["parents"] and owner["label"]=="A1-"+a
          and owner["arch"]==a and owner["panels"]==["warm"] and owner["action"]=="train"
          and item["run"]==d.name and item["weights"]==result["model_hash"]
          and item["checkpoint"]==c["init_sha256"] and item["step"]==96
          and c["init"]==str(d/"step-00096.pt") and result["step"]==96 and result["complete"]
          and json.loads((d/"evidence.json").read_bytes())["step-00096.pt"]["sha256"]==c["init_sha256"],
          "need the registered original prefix")
    return shared,result["model_hash"]


@torch.no_grad()
def evaluate(host,rows,c,out,start):
    shared,expected=validate(c)
    check(len(rows)==384 and len({r["group_id"] for r in rows})==384
          and all(r["role"]=="design" for r in rows),"A6d development")
    model=frozen_init(c,host).eval()
    check(model_hash(model)==expected,"adapter mismatch")
    versions=[p._version for p in host.model.parameters()]
    shared=shared.to(host.device)
    base=c["offset_base"]
    probes=[]
    counts=Counter()
    n=0
    correct=0
    with (out/"pred.jsonl").open("x") as log,gzip.open(out/"layouts.jsonl.gz","xt",compresslevel=1) as audit:
        for i,row in enumerate(rows):
            routes=host.images(row,[0],must_hit=True)
            slots=inputs(routes,base,c["k"],c,model)
            z=slots[-1]["z"]
            check(z.dtype==BF and z.shape==(c["k"],WIDTH) and len(slots[0]["z"])==16,"visual budget")
            u=full_update(model,z)
            m,parts=coefficient(u,shared)
            check(torch.equal((z.float()+u).to(BF),model(z)),"native replay")
            if i<4:
                probes.append(dict(view_id=row["view_id"],z=z.cpu(),u=u.cpu(),m=m.cpu()))
            info=slot_info(slots)
            key=dict(shared=c["offset_tensor"],update=tensor_hash(u),mean=tensor_hash(m))
            positions=None
            for mode,name in zip(MODES,c["routes"],strict=True):
                y=(z.float()+parts[mode]).to(BF)
                check(torch.isfinite(y).all() and (mode!="none" or torch.equal(y,z)),"invalid residual")
                altered=[slots[0],dict(slots[-1],z=y)]
                packed=[host.pack(altered,row["questions"][f]) for f in FIELDS]
                for p in packed:
                    a,b=p[3][-1]
                    check(torch.equal(p[0][a:b],y),"packed query drift")
                ids=[tensor_hash(p[1]) for p in packed]
                check(positions is None or positions==ids,"position drift")
                positions=ids
                dump(audit,dict(id=n,view_id=row["view_id"],route=name,slots=info,positions=ids,
                     offset=dict(**key,mode=mode,applied=tensor_hash(parts[mode]),after=tensor_hash(y))))
                logits=host.logits(packed)
                check(torch.isfinite(logits).all(),"unstable host")
                for f,v,p,winner in zip(FIELDS,logits,packed,logits.argmax(-1).tolist(),strict=True):
                    q=row["questions"][f]
                    r=question_record(host,out,c,row,f,q,name,slots,winner,v[p[2]].tolist(),len(p[0]),n)
                    correct+=int(q["answer"]==r["pred"])
                    dump(log,r)
                counts[mode]+=int(not torch.equal(z,y))
                n+=1
                del logits,packed
            if i==0 or (i+1)%16==0:
                note(processed=i+1,elapsed=time.monotonic()-start,predictions=n*len(FIELDS))
                log.flush()
            if time.monotonic()-start>=c["soft_limit"]:
                break
    torch.save(probes,out/"probes.pt")
    check(model_hash(model)==expected and versions==[p._version for p in host.model.parameters()]
          and not counts["none"] and host.hits==2*(i+1) and host.writes==0,"frozen state")
    return dict(complete=i+1==len(rows),model_hash=expected,weights=expected,processed=i+1,
                predictions=n*len(FIELDS),correct=correct,probes=len(probes),
                offset_version=VERSION,changed=dict(counts),template=c["offset_tensor"])
