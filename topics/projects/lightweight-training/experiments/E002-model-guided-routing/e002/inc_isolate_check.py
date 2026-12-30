"""N10/S9. Audit eligibility, structural isolation, reordering, coordinates, and every response."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import re
import shlex
import sys

import numpy as np
import torch

from . import inc_gain_check as gain,inc_isolate as worker,inc_isolate_input as maps,inc_isolate_vision as vi
from .cohort import Sample
from .config import digest
from .inc_account import verify_source,table
from .inc_cascade import X_MANIFEST
from .inc_cascade_check import load,jobs
from .inc_counterpart_check import positions
from .inc_fuse import require,read,sha
from .runlog import tensor_digest,write_json


def rank(geo,keep):
    """Exclude both window groups from percentile denominators and all top-k pools."""
    d,e,c=[np.array(geo[k],np.float32) for k in ("dev16","dev24","cos16")]
    require(d.shape==e.shape==c.shape==(576,) and np.isfinite([d,e,c]).all(),"geometry")
    require(len(keep)>=12 and sorted(set(keep))==keep,"readable indices")
    ids=np.array(keep,int)
    g=(np.float32(1)-c)[ids]
    def pct(scores):
        order=np.argsort(-scores[ids],kind="stable")
        return (len(ids)-np.argsort(order)).astype(np.float32)/np.float32(len(ids))
    scores=np.sqrt(pct(d)*pct(e))
    cells=sorted(ids[np.argsort(-scores,kind="stable")[:12]].tolist())
    return cells,float(np.sort(g)[-4:].astype(np.float64).mean())


def packet(lm,ad,q,ref,cells):
    inp,template,_,end=gain.layout(lm,"ad" if ad else "qwen",q["body"])
    text=inp["text_tokens"]
    pos=positions(ref,cells,text,ad)
    require(int(pos.max())==end,"lost text positions")
    return (dict(inp,rows_ref=len(ref),rows_query=len(cells),length=text+len(ref)+len(cells),
                 query_index="all" if len(cells)==576 else [i+17+(676 if ad else 576) for i in cells]),
            template,tensor_digest(pos),end)


def validate(z,model,s,q,rid,arm,route,cell_list,g16,fp,lm,doc,bank):
    k=q["question_id"]
    require(z["key"]==[route,arm,k] and z["status"]=="passed" and z["test"]=="inc-isolate" and
            z["fingerprint"]==fp and z["arm"]==route and z["variant"]==arm and z["model"]==model
            and z["support"]==s and z["question_id"]==z["asked_id"]==k and
            all(z[a]==q[a] for a in ("pair_id","kind","view_id","role","truth_letter")),"answer identity")
    r=gain.POOL if route=="all28" else gain.ALL
    inp,template,pos,end=packet(lm,model=="ad",q,r,cell_list)
    sel=z["selection"]
    require(z["input"]==inp and sel["template_sha256"]==template and sel["pos_sha256"]==pos
            and sel["endpoint"]==end and sel["query_cells"]==cell_list and sel["ref_anchors"]==r
            and sel["support_view_id"]==rid and sel["support"]==s and sel["g16"]==g16 and
            (sel["geometry"] is not None)==(route=="all28") and sel["query_pixels"]==doc["query_pixels"]
            and sel["ref_pixels"]==doc["ref_pixels"] and sel["comparison"]==("off" if model=="ad" else "absent"),
            "geometry, rows or positions")
    rh,ri,vh,qi=sel["row_hashes"]
    require(all(re.fullmatch("[0-9a-f]{64}",x) for x in (rh,vh,doc["ref_z"],sel["embeds_sha256"]))
            and ri==tensor_digest(torch.tensor(r)) and qi==tensor_digest(torch.tensor(cell_list))
            and bank.setdefault((model,doc["ref_pixels"],len(r)),rh)==rh and
            (len(r)!=576 or rh==doc["ref_z"]),"actual rows")
    tap=doc["arms"]["a" if arm=="00" else arm]["z"]
    require((len(cell_list)!=576 or vh==tap) and
            bank.setdefault((model,tap,tuple(cell_list)),vh)==vh,"changed query bytes")
    return gain.decode(z,q,lm)


def witness(doc,model,s,item,q,trial,pixels,fp):
    require(doc["key"]==[item] and doc["status"]=="passed" and doc["model"]==model and doc["support"]==s and
            doc["fingerprint"]==fp and doc["view_id"]==item and doc["pair_id"]==q["pair_id"] and
            doc["ref"]==trial["support_id"] and all(doc[k]==trial[k] for k in ("truth","placebo","readable")),
            "certificate key")
    require(doc["query_pixels"]==pixels[item]["sha0"] and doc["ref_pixels"]==pixels[doc["ref"]]["sha0"],
            "physical pixels")
    trace=doc["trace"]
    vi.check_trace(trace,model=="ad",trial["truth"],trial["placebo"])
    require(trace["hashes"]==doc["arms"] and trace["ref_z"]==(doc["ref_z"] if model=="ad" else None),
            "unmatched trace")
    return trace


def summarize(technical,tag,trace):
    for contrast in ("delta","cut_vs_reorder"):
        for arm,measure in trace[contrast].items():
            for tap,values in measure.items():
                technical.append(dict(**tag,contrast=contrast,arm=arm,tap=tap,**values))


def records(root,sample,folder,part,s,files,cmd,proof,shards,params):
    pairs,trials,qs,scores,old,pixels,bank,models,counts,seen,technical=params
    meta=folder/"provenance/isolate.json"
    spec=load(meta,proof)
    fp,model=proof[str(meta)],spec["model"]
    lm=models[model]
    args={"--source":str(root/"dataset"),"--pairs":str(folder/"pairs.json"),"--model":model,"--support":s}
    require(len(cmd)==9 and dict(zip(cmd[1::2],cmd[2::2],strict=True))==args and
            spec==worker.metadata(sample,folder/"pairs.json",model,s,files),"command or metadata")
    log=load(folder/"logs/latest.json",proof)
    end=json.loads(read(folder/"logs/timing.jsonl",proof).splitlines()[-1])
    path=folder/"answers/isolate.jsonl"
    cert=folder/"provenance/separation.jsonl"
    raw=read(path,proof).splitlines()
    traces=read(cert,proof).splitlines()
    n=2*len(part)
    ledger=end["counts"]
    require(end["event"]=="end" and end["name"]=="inc-isolate" and end["status"]=="passed"
            and end["fingerprint"]==fp and log["pid"]==end["pid"] and log["code"]==0
            and end["notes"]["answers"]==proof[str(path)] and end["notes"]["certificates"]==proof[str(cert)]
            and ledger["pairs"]==len(part) and len(traces)==n and ledger["records"]==len(raw)==
            end["notes"]["n"]==n*6*len(worker.ROUTES[model]) and ledger["geometry_prefix"]==n and
            ledger["replay_blocks"]==182*n and ledger["replay_merger"]==7*n
            and ledger["replay_compare"]==(7*n if model=="ad" else 0)
            and ledger["paired_tower" if model=="ad" else "query_vision"]==n,"worker ledger")
    shards[str(path)]=dict(sha256=proof[str(path)],certificates=proof[str(cert)],metadata=fp,
                           model=model,support=s,counts=ledger)
    idx=rec=0
    local=Counter()
    for pid in part:
        p=pairs[pid]
        t=trials[pid,s]
        require((model,s,pid) not in seen and t["eligible"] and p["support"][s]==t["support_id"],"group")
        seen.add((model,s,pid))
        for role,item in sample.sides(p):
            view=item["view_id"]
            qid=view+"::binary"
            q=qs[qid]
            require(q["role"]==role and q["prefix"]==lm.prefix,"role or prefix")
            doc=json.loads(traces[idx])
            idx+=1
            trace=witness(doc,model,s,view,q,t,pixels,fp)
            tag=dict(pair_id=pid,view_id=view,model=model,support=s,role=role,shard=folder.name,
                     n_windows=t["n_windows"],n_readable=len(t["readable"]),certificate_line=idx)
            summarize(technical,tag,trace)
            prior=defaultdict(dict)
            for cell in ("00",*vi.ARMS):
                g=None
                for route in worker.ROUTES[model]:
                    row=raw[rec]
                    rec+=1
                    z=json.loads(row)
                    parent,loc=old[s,route,qid]
                    cells=gain.ALL if cell=="00" else t["readable"]
                    if route=="all28":
                        geo=z["selection"]["geometry"]
                        standard,base=gain.geometry(geo)
                        if cell=="00":
                            cells,g=standard["all28"],base
                            require(g==scores[s,"g16",qid],"native g16")
                        else:
                            cells,g=rank(geo,t["readable"])
                            if cell=="a":
                                require(geo==prior[route]["00"]["selection"]["geometry"],"readout-only")
                    event=validate(z,model,s,q,t["support_id"],cell,route,cells,g,fp,lm,doc,bank)
                    origin=gain.check_origin(z,parent,loc,prior[route],pid==part[0])
                    prior[route][cell]=z
                    counts[origin]+=1
                    local[origin]+=1
                    if origin in ("replays","new"):
                        local["tokens"]+=event["steps"]
                    if cell=="00":
                        require(event["m"]==gain.inc_score.join(parent,q)["m"],"native m")
                        continue
                    yield dict(**tag,question_id=qid,product=p["product"],camera=p["camera"],batch=p["batch"],
                               code=p["code"],bin=p["bin"],route=route,cell=cell,support_view_id=t["support_id"],
                               g16=g,rows_ref=z["input"]["rows_ref"],rows_query=len(cells),
                               query_cells=json.dumps(cells,separators=(",",":")),origin=origin,
                               line=rec,row_sha=sha(row),**event)
    require(idx==len(traces) and rec==len(raw) and ledger["replays"]==local["replays"]
            and ledger["generations"]==local["replays"]+local["new"]
            and ledger["generated_tokens"]==local["tokens"]
            and ledger.get("reused",0)==local["aliases"]+local["reused"],"generation counts")


def run(root,stage,out):
    root,out=root.resolve(strict=True),out.resolve()
    require(__debug__ and stage=="isolate01" and out==root/"summary/isolate" and not out.exists(),"fresh X")
    proof={}
    pairs,qs,scores=gain.baseline(root,proof)
    old=gain.parents(root,qs,scores,proof)
    pixels=gain.inc_gain_input.index(root)
    trials=maps.index(root)
    for f in ("isolate-input/audit.json","isolate-input/inputs.jsonl","gain-input/audit.json",
              "gain-input/views.jsonl","shift-stats/audit.json"):
        proof[str(root/"summary"/f)]=digest(root/"summary"/f)
    sample=Sample(root/"dataset")
    models={k:gain.tokenizer(k) for k in worker.ROUTES}
    spec=load(root/f"config/{stage}.queue.json",proof)
    snap=verify_source(root,stage,spec)
    proof[str(root/f"provenance/{stage}/source.tar.gz")]=snap["tar_sha256"]
    seen,bank,shards,technical,rows,counts=set(),{},{},[],[],Counter()
    params=pairs,trials,qs,scores,old,pixels,bank,models,counts,seen,technical
    for args in jobs(root,stage,X_MANIFEST,proof,"e002.inc_isolate"):
        rows.extend(records(root,sample,*args,proof,shards,params))
    domain={(m,s,i) for (i,s),t in trials.items() if t["eligible"] for m in models}
    n=len(domain)//4
    require(n==351 and seen==domain and len(rows)==n*60 and sum(counts.values())==n*72 and
            len(technical)==n*8*18 and counts["replays"]+counts["reused"]==12*n,"complete crossing")
    changes=defaultdict(list)
    for z in technical:
        k=tuple(z[j] for j in ("model","support","role","contrast","arm","tap"))
        changes[k].append(z)
    dose=[]
    for (model,s,role,contrast,arm,tap),vals in sorted(changes.items()):
        require(len(vals)==n,"dose coverage")
        dose.append(dict(model=model,support=s,role=role,contrast=contrast,arm=arm,tap=tap,n=n,
              zero=sum(not z["changed_cells"] for z in vals),changed=sum(z["changed_cells"] for z in vals),
              total=sum(z["n_readable"] for z in vals),mean_abs=float(np.mean([z["mean_abs"] for z in vals])),
              max_abs=max(z["max_abs"] for z in vals)))
    out.mkdir()
    table(out/"cases.csv",rows)
    table(out/"dose.csv",dose)
    table(out/"technical.csv",technical)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),manifest=X_MANIFEST,n=n,
        source=str(root/"dataset"),stage=stage,counts=dict(counts),inputs=proof,shards=shards,
        effective=all(z["changed"]>0 for z in dose if z["contrast"]=="cut_vs_reorder"),
        sha={f:digest(out/f) for f in ("cases.csv","technical.csv","dose.csv")},module=digest(__file__),
        helper=digest(gain.__file__),parents=gain.PARENTS,
        scope="X binary, annotation-dependent diagnostic. 00 verified against N7 parents. "
              "Technical rows cover U only. Each bitmap uses raster index 0 at the low bit. "
              "Embedding bytes and zero H7 equality attested during real vision calls."))
    print(out,n,len(rows),dict(counts))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--stage",default="isolate01")
    run(**vars(p.parse_args()))
