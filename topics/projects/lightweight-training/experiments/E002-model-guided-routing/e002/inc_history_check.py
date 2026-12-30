"""O5 acceptance. Rebuild all frozen endpoints, question keys, banks and answer links."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import re
import shlex
import sys

import numpy as np
import torch

from . import inc_history as w,inc_history_op as op,inc_gain_check as score,inc_cascade_check as c
from .inc_account import table,verify_source
from .inc_fuse import require, read
from .config import digest
from .runlog import write_json,tensor_digest

ALL = list(range(576))
INDEX = tensor_digest(torch.arange(576))
HEX = re.compile("[0-9a-f]{64}")


def binding(cert,receipt,stock,steps):
    require(all(cert[k]==receipt[k] for k in ("prefix_sha","columns","arm","initial_sha","bank_sha","direct"))
            and receipt["live_sha"]==stock["bank_sha"] and receipt["steps"]==steps,
            "delivery not from paired bank")


def physical(sel,lm,q,m,s,rid,entry,ref):
    inp,t,pos,end=score.layout(lm,m,q["body"])
    require(HEX.fullmatch(sel["embeds_sha256"]) and sel==dict(
        ref_anchors=ALL,query_cells=ALL,support=s,support_view_id=rid,query_pixels=entry["query_pixels"],
        ref_pixels=ref[0],comparison="off" if m=="ad" else "absent",
        row_hashes=[ref[1],INDEX,entry["query_sha"],INDEX],template_sha256=t,pos_sha256=pos,
        endpoint=end,embeds_sha256=sel["embeds_sha256"]),"wrong packed input")
    return inp


def audit(root,wave):
    old=w.history(root)
    proof={}
    sample=w.Sample(root/"dataset")
    pmap,groups,h=c.cohort(root/"dataset/data",proof)
    require(h==w.X_MANIFEST==sample.manifest_sha256 and len(groups)==720,"X")
    entries,_=w.b8.index(old)
    for name in ("audit.json","inputs.jsonl"):
        f=old/"summary/subspace-design"/name
        proof[str(f)]=digest(f)
    refs=w.references(entries)
    donors=w.camera.allocation(sample)
    originals={m:w.j5(old,m,proof) for m in w.swap.MODELS}
    lms={m:score.tokenizer(m) for m in w.swap.MODELS}
    queue=c.load(root/f"config/{wave}.queue.json",proof)
    snap=verify_source(root,wave,queue)
    proof[str(root/f"provenance/{wave}/source.tar.gz")]=snap["tar_sha256"]
    require(len(queue["jobs"])==32 and all(j["cmd"][0]=="e002.inc_history" for j in queue["jobs"]),"queue")
    cases,counts,seen,prefixes=[],Counter(),set(),{}
    measures=defaultdict(list)
    for folder,part,s,files,cmd in c.jobs(root,wave,h,proof,"e002.inc_history"):
        cfg=folder/"provenance/history.json"
        param=c.load(cfg,proof)
        m=param["model"]
        fp=proof[str(cfg)]
        require(len(cmd)==9 and dict(zip(cmd[1::2],cmd[2::2],strict=True))==
                {"--source":str(root/"dataset"),"--pairs":str(folder/"pairs.json"),"--support":s,"--model":m}
                and param==w.header(root/"dataset",folder/"pairs.json",m,s,files),"shard header")
        log=json.loads(read(folder/"logs/timing.jsonl",proof).splitlines()[-1])
        latest=c.load(folder/"logs/latest.json",proof)
        require(log["name"]=="inc-history" and log["status"]=="passed" and log["fingerprint"]==fp
                and latest["pid"]==log["pid"] and latest["code"]==0,"worker identity")
        certs=folder/"provenance/items.jsonl"
        raw=folder/"answers/history.jsonl"
        for f in (certs,raw):
            proof[str(f)]=digest(f)
        count=Counter(pairs=len(part))
        with certs.open("rb") as docs,raw.open("rb") as stream:
            for i in part:
                p=pmap[i]
                require((m,s,i) not in seen,"duplicate assignment")
                seen.add((m,s,i))
                first=i==part[0]
                for mode,k in zip(w.MODES,w.SUP[s],strict=True):
                    rid=donors[i][k]
                    z=json.loads(next(docs))
                    require(z["status"]=="passed" and z["key"]==[i,mode] and z["camera_mode"]==mode
                        and z["ref_id"]==rid and z["pair_id"]==i and z["source_key"]==k and z["model"]==m
                        and z["support"]==s and z["fingerprint"]==fp,"assignment")
                    count.update({"paired_tower":2} if m=="ad" else {"single_query":2,"single_ref":1})
                    banks,answers=z["banks"],z["answers"]
                    require(set(banks)==set(w.ARMS) and len({v["bank_sha"] for v in banks.values()})==4
                        and set(answers)=={p[r]["view_id"]+"::binary" for r in ("visible","normal")},"coverage")
                    base=banks["a"]
                    for arm in w.ARMS:
                        pair=banks[arm]
                        op.validate_capture(pair,arm,first)
                        sig=(pair["prefix_sha"],pair["initial_sha"],pair["bank_sha"])
                        require(sig[:2]==(base["prefix_sha"],base["initial_sha"]) and
                                prefixes.setdefault((m,rid,arm),sig)==sig,"normal library depends on query")
                        count.update(captures=1)
                        measures["capture",m,s,mode,arm,"both",first].append(pair["doses"])
                        for role,item in sample.sides(p):
                            v=item["view_id"]
                            qid=v+"::binary"
                            q=sample.by_question[qid]
                            rec=answers[qid]
                            require(set(rec["arms"])==set(w.ARMS),"receipt coverage")
                            sel=rec["selection"]
                            inp=physical(sel,lms[m],q,m,s,rid,entries[m,s,v],refs[m,rid])
                            oldrow,loc=originals[m].get((k,qid),(None,None))
                            require(rec["parent"]==loc and (oldrow is None or oldrow["selection"]==sel),"natural link")
                            link=rec["arms"][arm]
                            source=("replay" if first else "reuse") if arm=="a" and oldrow else "new"
                            require(link["origin"]==source,"reuse policy")
                            count.update(tests=1,**{source:1})
                            receipt=link["receipt"]
                            if source=="reuse":
                                require(receipt is None,"spurious delivery")
                                row=oldrow
                            else:
                                row=json.loads(next(stream))
                                require(row["key"]==[mode,arm,qid] and row["test"]=="inc-history" and
                                    row["variant"]==row["arm"]==arm and row["model"]==m and row["source_key"]==k
                                    and row["support"]==s and row["camera_mode"]==mode and row["origin"]==source
                                    and row["selection"]==sel and row["status"]=="passed" and row["fingerprint"]==fp
                                    and 0<=row["seconds"]<np.inf,"answer record")
                                if source=="replay":
                                    require(all(row[t]==oldrow[t] for t in w.b8.KEEP),"J5 answer drift")
                                op.validate_delivery(receipt,arm,first)
                                binding(pair,receipt,base,row["answer"]["steps"])
                                count.update(generations=1,tokens=row["answer"]["steps"])
                                measures["delivery",m,s,mode,arm,role,first].append(receipt["doses"])
                            require(row["input"]==inp and row["asked_id"]==qid and
                                row["body_sha256"]==hashlib.sha256(q["body"].encode()).hexdigest() and
                                all(row[t]==q[t] for t in ("question_id","view_id","pair_id","role","kind","product",
                                    "camera","small_batch","defect_code","area_bin","truth_letter","truth_semantic")),
                                "label alignment")
                            y=score.decode(row,q,lms[m])
                            case={t:p[t] for t in ("pair_id","product","batch","camera","bin","code")}
                            case.update(model=m,support=s,camera_mode=mode,arm=arm,role=role,
                                view_id=v,question_id=qid,ref_id=rid,origin=source,shard=folder.name,**y)
                            cases.append(case)
            require(not stream.read(1) and not docs.read(1),"trailing answers")
        require(log["counts"]==dict(count) and log["notes"]==dict(certificates=proof[str(certs)],
            answers=proof[str(raw)],n=count["generations"]),"worker ledger")
        counts.update(count)
    require(len(seen)==1440 and len(cases)==23040 and len(prefixes)==1440 and
            counts["captures"]==11520 and counts["replay"]+counts["reuse"]==4320,"cohort ledger")
    return proof,counts,cases,measures


def dose_rows(measures):
    out=defaultdict(list)
    for (phase,m,s,mode,arm,role,direct),values in sorted(measures.items()):
        names=op.CAPTURE_MEASURES if phase=="capture" else op.DELIVERY_MEASURES
        arr=np.asarray(values,dtype=float)
        require(arr.shape==(len(values),28,len(names)),"dose dimensions")
        for layer,mean in enumerate(arr.mean(axis=0),1):
            row=dict(model=m,support=s,camera_mode=mode,arm=arm,role=role,direct=int(direct),
                     layer=layer,n=len(values))
            row.update(zip(names,mean,strict=True))
            row["min_changed"]=int(arr[:,layer-1,names.index("changed")].min())
            row["max_changed"]=int(arr[:,layer-1,names.index("changed")].max())
            out[phase].append(row)
    return out


def readers(cases):
    books=defaultdict(Counter)
    for case in cases:
        group=tuple(case[k] for k in ("model","support","camera_mode","arm","role"))
        book=books[group]
        book.update(n=1,tie=case["tie"],changed_tie=case["changed_tie"])
        for reader in ("pred","strict","period","library"):
            term=case[reader] or "invalid"
            require(term in ("Yes","No","invalid"),"unknown binary prediction")
            book[reader+"_"+term]+=1
    result=[]
    for (m,s,mode,a,r),counts in sorted(books.items()):
        require(counts["n"]==360,"reader coverage")
        for key in ("pred","strict","period","library"):
            for ans in ("Yes","No","invalid"):
                counts[key+"_"+ans]+=0
        result.append(dict(model=m,support=s,camera_mode=mode,arm=a,role=r,**counts))
    require(len(result)==64,"arm coverage")
    return result


def save(root,stage,out):
    require(__debug__ and out==root/"summary/history" and not out.exists()
            and stage in ("history01","history01b"),"fresh history audit")
    proof,counts,cases,doses=audit(root,stage)
    export=dict(cases=cases,readers=readers(cases),**dose_rows(doses))
    out.mkdir()
    for name,rows in export.items():
        table(out/(name+".csv"),rows)
    write_json(out/"audit.json",dict(stage=stage,root=str(root),manifest=w.X_MANIFEST,n=360,
        inputs=proof,counts=dict(counts),command=shlex.join(sys.orig_argv),module=digest(__file__),
        modules={str(m.__file__):digest(m.__file__) for m in (w,op,score,c,w.b8,w.swap,w.camera)},
        sha={p.name:digest(p) for p in out.glob("*.csv")},
        scope="Full reference and query at fixed positions without AD comparison rows. "
        "Only query rows see the alternate reference history. The suffix can still read the affected query. "
        "Direct measures of reconstruction are available on the first pair of each shard. "
        "A reused natural readout has no separate delivery or dose."))
    print(out,counts,{k:len(v) for k,v in export.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--stage",required=True)
    p.add_argument("--out",type=Path,required=True)
    save(**vars(p.parse_args()))
