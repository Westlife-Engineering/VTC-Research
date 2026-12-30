"""U1. Check real answer changes, frozen endpoint joins, nomination provenance and finite step sizes."""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import shlex
import sys

import numpy as np
import torch

from . import inc_shared_input as spec,inc_shared as worker,inc_shared_tangent as op
from . import inc_score,scoring
from .cohort import Sample
from .config import NO,YES,EOS,digest
from .inc_account import table,verify_source
from .inc_cascade import X_MANIFEST
from .inc_cascade_check import load,jobs
from .inc_counterpart_check import positions
from .inc_fuse import cohort,read,require,sha
from .inc_order_check import validate_answer
from .inc_source_swap_check import tokenizer
from .lm import TOP
from .main_table import candidates
from .runlog import tensor_digest,write_json

G_BYTES=12*3584*4
POOL=[i*24+j for i in range(0,24,6) for j in range(0,24,6)]
CONTEXT="pair_id donor_id view_id support product camera batch bin code role".split()


def measures(q,scores):
    target=q["truth_letter"]
    if q["kind"]=="binary":
        contrast=scores["Yes"]-scores["No"]
        return (contrast if target=="Yes" else -contrast),contrast,"No"
    none,=[x for x,v in q["menu"].items() if v==scoring.NONE]
    active=[k for k in scores if k!=none]
    gate=float(np.logaddexp.reduce([scores[k] for k in active]))-scores[none]
    if target==none:
        return -gate,gate,none
    others=[scores[k] for k in active if k!=target]
    return scores[target]-float(np.logaddexp.reduce(others)),gate,none


@lru_cache(maxsize=2048)
def layout(lm,body,cells):
    ids=lm.ids_for(lm.template(body),[576,576])
    require(lm.layout(ids)==[(15,591),(593,1169)],"template")
    spans=lm.text_spans(ids,body)
    text=ids.numel()-1152
    pos=positions(POOL,list(cells),text,False)
    info=dict(rows_ref=16,rows_query=12,length=28+text,text_tokens=text,
              stem_tokens=spans.stem.numel(),option_tokens=spans.options.numel(),
              query_index=[593+i for i in cells])
    return info,tensor_digest(ids),tensor_digest(pos),int(pos.max())


def packet(lm,sel,q,row,activation,bank):
    cells=row["cells"]
    expected=list(row["row_hashes"])
    expected[2]=activation
    inp,temp,pos,end=layout(lm,q["body"],tuple(cells))
    require(sel["row_hashes"]==expected and sel["ref_anchors"]==POOL and sel["query_cells"]==cells and
            sel["template_sha256"]==temp and sel["endpoint"]==end and sel["pos_sha256"]==pos and
            sel["support"]==row["support"] and sel["support_view_id"]==row["support_view_id"],"actual inputs")
    h=sel["embeds_sha256"]
    require(re.fullmatch("[a-f0-9]{64}",h) and bank.setdefault((temp,pos,*expected),h)==h and
            bank.setdefault((temp,pos,h),expected)==expected,"nonunique input mapping")
    return inp


def answer(z,q,lm):
    validate_answer(z,q)
    a=z["answer"]
    result=inc_score.join(z,q)
    names=list(q["options"]) if q["kind"]!="binary" else ["Yes","No"]
    mapping=dict(zip(candidates(q),names,strict=True))
    tok,log=a["top"]
    require(len(tok)==len(set(tok))==len(log)==TOP and all(map(math.isfinite,log)) and log[0]>log[-1] and
            log==sorted(log,reverse=True),"BF16 logit audit")
    first,lib=result["first"],result["library"]
    best={i for i,v in zip(tok,log) if v==log[0]}
    tied=[i for i in mapping if i in best]
    eos=a["ids"][-1] in EOS
    require(a["text"]==lm.tok.decode(a["ids"],skip_special_tokens=True) and
            a["decode_first"]==(z["selection"]["endpoint"]+1 if a["steps"]>1 else None)
            and a["stop"]==("eos" if eos else "limit") and (eos or a["steps"]==q["max_new_tokens"])
            and not set(a["ids"][:-1])&set(EOS) and a["first_in_candidates"]==(first in mapping) and
            lib==min(best) and a["bf16_tie"]==(len(tied)>1) and first==(
                max(tied,key=lambda i:z["scores"][mapping[i]]) if len(tied)>1 else lib),"greedy or tie")
    score,gate,none=measures(q,z["scores"])
    return dict(score=score,separation=gate,correct=int(result["correct"]),invalid=int(result["invalid"]),
                none=int(result["pred"]==none),tie=int(result["tie"]),changed_tie=int(first!=lib),
                strict_correct=int(scoring.outcome(q,a,"strict")["correct"]),
                period_correct=int(scoring.outcome(q,a,"period")["correct"]),
                library_first_correct=int(mapping.get(lib)==q["truth_letter"]),
                first_in_candidates=int(a["first_in_candidates"]),first_token=first,library_token=lib,
                pred=result["pred"],truth=q["truth_letter"],steps=a["steps"])


def nomination(q,m,row,tape,cache,lm,bank):
    names=["Yes","No"] if q["kind"]=="binary" else list(q["options"])
    rival=[n for n in names if n!=q["truth_letter"] and q["menu"].get(n)!=scoring.NONE]
    scores=m["scores"]
    require(set(scores)==set(names) and all(math.isfinite(v) for v in scores.values()) and
            abs(sum(math.exp(x) for x in scores.values())-1)<1.e-5 and m["rivals"]==rival and
            m["target"]==q["truth_letter"] and m["source_view"]==row["view_id"] and
            abs(m["margin"]-measures(q,scores)[0])<1.e-5,"candidate margin")
    sel=m["selection"]
    packet(lm,sel,q,row,row["row_hashes"][2],bank)
    key=tuple(sel[k] for k in ("template_sha256","pos_sha256","embeds_sha256"))+(m["target"],)
    if key not in cache:
        require(m["offset"]==len(cache)*G_BYTES,"noncontiguous gradient file")
    require(cache.setdefault(key,m)==m,"inconsistent reuse")
    start=m["offset"]
    data=tape[start:start+G_BYTES]
    require(len(data)==G_BYTES and sha(data)==m["grad_sha256"],"gradient bytes")
    g=torch.frombuffer(bytearray(data),dtype=torch.float32).reshape(12,3584)
    norms=g.double().norm(dim=1)
    require(torch.isfinite(g).all() and (norms>0).all() and
            np.allclose(m["grad_row_norm"],norms.numpy(),atol=0,rtol=1e-10) and
            math.isclose(float(norms.norm()),m["grad_norm"],rel_tol=1e-10) and
            float(g.abs().max())==m["grad_abs_max"],"gradient dose")
    return g


def angles(dose,arm):
    require(len(dose["angle"])==12 and dose["changed_rows"]==12*int(arm!="a") and
            np.isfinite([dose[k] for k in ("angle","norm_error","delta_l2")]).all(),"geometry")
    return dict(angle_min=dose["angle_min"],angle_max=dose["angle_max"],angle_mean=dose["angle_mean"],
                norm_error_max=dose["norm_error_max"],changed_rows=dose["changed_rows"])


def shard(root,stage,folder,ids,s,files,cmd,proof):
    path=folder/"provenance/shared.json"
    info=load(path,proof)
    fp=proof[str(path)]
    require(info==worker.metadata(root,folder/"pairs.json",s,files) and cmd==[
        "e002.inc_shared","--source",str(root/"dataset"),"--pairs",str(folder/"pairs.json"),"--support",s],
        "command")
    end=json.loads(read(folder/"logs/timing.jsonl",proof).splitlines()[-1])
    log=load(folder/"logs/latest.json",proof)
    raw=read(folder/"answers/shared.jsonl",proof).splitlines()
    docs=read(folder/"provenance/activation.jsonl",proof).splitlines()
    tape=read(folder/"provenance/gradients.bin",proof)
    counts=end["counts"]
    require(end["name"]=="inc-shared" and end["event"]=="end" and end["status"]=="passed" and
            end["fingerprint"]==fp and log["pid"]==end["pid"] and log["code"]==0 and
            counts["pairs"]==len(ids) and counts["records"]==len(raw)==210*len(ids) and
            end["notes"]["answers"]==proof[str(folder/"answers/shared.jsonl")] and
            end["notes"]["witnesses"]==proof[str(folder/"provenance/activation.jsonl")] and
            end["notes"]["gradients"]==proof[str(folder/"provenance/gradients.bin")] and
            len(tape)==G_BYTES*counts["nominations"] and len(docs)==2*len(ids),"worker ledger")
    return fp,raw,docs,tape,counts,end["notes"]["peak_bytes"]

def run(root,stage,out):
    root,out=root.resolve(strict=True),out.resolve()
    require(__debug__ and stage=="shared01" and out==root/"summary/shared" and not out.exists(),"fresh shared")
    proof={}
    sample=Sample(root/"dataset")
    queue=load(root/f"config/{stage}.queue.json",proof)
    snap=verify_source(root,stage,queue)
    proof[str(root/f"provenance/{stage}/source.tar.gz")]=snap["tar_sha256"]
    mapping=spec.index(root)
    base,_,_=spec.build(root,sample,proof)
    require(mapping=={(z["support"],z["view_id"]):z for z in base},"camera and rank replay")
    for k in ("shared-input/audit.json","shared-input/inputs.jsonl","subspace-design/audit.json",
              "subspace-design/inputs.jsonl","subspace-proof/audit.json"):
        f=root/"summary"/k
        proof[str(f)]=digest(f)
    lm=tokenizer("qwen")
    seen,bank,shards,ledger_all=set(),{},{},Counter()
    observations,doses,source_check=[],[],[]
    for folder,part,s,files,cmd in jobs(root,stage,X_MANIFEST,proof,"e002.inc_shared"):
        fp,raw,docs,tape,counts,peak=shard(root,stage,folder,part,s,files,cmd,proof)
        states,old=worker.read_state(root,sample,s,set(part),proof)
        stream=enumerate(raw,1)
        cache,used={},Counter()
        for line,doc0 in enumerate(docs,1):
            doc=json.loads(doc0)
            pid,role=part[(line-1)//2],spec.ROLES[(line-1)%2]
            v=doc["view_id"]
            row,ref,x=states[v]
            require((s,v) not in seen and doc["status"]=="passed" and doc["fingerprint"]==fp and doc["key"]==[v]
                    and doc["support"]==s and row["pair_id"]==pid and row["role"]==role and
                    doc["donor_view"]==row["donor_view"],"certificate or order")
            seen.add((s,v))
            context={k:row[k] for k in CONTEXT}
            other,_,y=states[doc["donor_view"]]
            require(row["support_view_id"]==other["support_view_id"] and row["role"]==other["role"]
                    and row["donor_id"]==other["pair_id"],"matched control")
            qs=spec.questions(sample,v)
            gradients=[]
            for field,selected in (("own",row),("other",other)):
                gradients.append({k:nomination(qs[k],doc[field][k],selected,tape,cache,lm,bank) for k in "btl"})
            act,dose=op.geometry(x,y,*gradients,row["order"],other["order"])
            require(doc["arms"]=={k:tensor_digest(value) for k,value in act.items()} and
                    len(set(doc["arms"].values()))==len(op.ARMS),"activation replay")
            for arm in op.ARMS:
                real=angles(dose[arm],arm)
                require(all(np.allclose(doc["dose"][arm][k],value,rtol=1e-10,atol=1e-12)
                            for k,value in dose[arm].items()),"actual angle and norm")
                doses.append(dict(**context,arm=arm,**real))
            for target in spec.TARGETS:
                q=qs[target]
                for arm in op.ARMS:
                    offset,b=next(stream)
                    z=json.loads(b)
                    sel=z["selection"]
                    inp=packet(lm,sel,q,row,doc["arms"][arm],bank)
                    require(z["key"]==[target,arm,v] and z["arm"]==z["variant"]==arm and
                        z["status"]=="passed" and z["test"]=="inc-shared" and z["target"]==target and
                        z["support"]==s and z["input"]==inp and z["donor_id"]==row["donor_id"] and
                        z["fingerprint"]==fp and z["question_id"]==q["question_id"] and
                        z["asked_id"]==q.get("asked_id",q["question_id"]),"answer identity")
                    value=answer(z,q,lm)
                    origin="new"
                    if arm=="a" and target in spec.KIND:
                        before,loc=old[q["question_id"]]
                        require(z["parent"]==loc and all(z[k]==before[k] for k in worker.packet.KEEP) and
                              doc["own"][target]["selection"]==sel,"actual source")
                        origin="replay" if pid==part[0] else "reuse"
                        m=doc["own"][target]
                        diff=max(abs(t-m["scores"][a]) for a,t in z["scores"].items())
                        require(doc["drift"][target]==diff,"nomination logits")
                        source_check.append(dict(**context,target=target,opening_gap=diff,
                            loss_gap=abs(m["margin"]-value["score"]),grad_norm=m["grad_norm"],
                            donor_grad_norm=doc["other"][target]["grad_norm"]))
                    else:
                        require(z["parent"] is None,"unearned reuse")
                    require(z["origin"]==origin,"origin")
                    if origin=="reuse":
                        require(z["seconds"]==0,"reused seconds")
                        used["reused"]+=1
                    else:
                        used.update(generations=1,generated_tokens=value["steps"],replays=int(origin=="replay"))
                    observations.append(dict(**context,arm=arm,target=target,origin=origin,shard=folder.name,
                         line=offset,row_sha=sha(b),witness_line=line,**value))
        used["nominations"]=len(cache)
        used["gradient_reuse"]=len(docs)*6-len(cache)
        require(next(stream,None) is None and all(counts[k]==v for k,v in used.items()) and
                used["replays"]==6 and used["reused"]+6==6*len(part),"ledger totals")
        ledger_all.update(used)
        f=folder/"answers/shared.jsonl"
        shards[str(f)]=dict(sha256=proof[str(f)],metadata=fp,support=s,counts=counts,peak_bytes=peak)
    require(seen==mapping.keys() and len(observations)==26040 and len(doses)==5208 and len(source_check)==744,
            "U1 coverage")
    sums=[]
    for s in spec.SUPPORTS:
        for role in spec.ROLES:
            for arm in op.ARMS:
                group=[z for z in doses if (z["support"],z["role"],z["arm"])==(s,role,arm)]
                sums.append(dict(support=s,role=role,arm=arm,n=len(group),
                    angle_min=min(z["angle_min"] for z in group),angle_max=max(z["angle_max"] for z in group),
                    angle_mean=float(np.mean([z["angle_mean"] for z in group])),
                    norm_error_max=max(z["norm_error_max"] for z in group),
                    changed_rows=sum(z["changed_rows"] for z in group)))
    out.mkdir()
    for name,values in (("cases",observations),("doses",doses),("main",sums),("proposals",source_check)):
        table(out/(name+".csv"),values)
    audit=dict(command=shlex.join(sys.orig_argv),manifest=X_MANIFEST,source=str(root/"dataset"),n=62,stage=stage,
        counts=dict(ledger_all),observations=len(observations),shards=shards,module=digest(__file__),
        inputs=proof,sha={f.name:digest(f) for f in out.glob("*.csv")},
        max_drift=max(z["opening_gap"] for z in source_check),
        min_angle=min(z["angle_min"] for z in sums if z["arm"]!="a"),
        max_angle=max(z["angle_max"] for z in sums),max_norm_error=max(z["norm_error_max"] for z in sums),
        scope="Gold labels and counterfactual donors for an offline activation diagnostic only. "
              "Drift compares no-cache gradient nomination versus actual cached decoding. "
              "Gradients are worker observations. The CPU audit replays every arm from gradient bytes.")
    write_json(out/"audit.json",audit)
    print(out,dict(ledger_all),audit["max_drift"],audit["min_angle"],audit["max_angle"],audit["max_norm_error"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--stage",default="shared01")
    p.add_argument("--out",type=Path,required=True)
    run(**vars(p.parse_args()))
