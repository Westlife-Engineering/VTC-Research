"""B8 CPU linkage. Verify all replayed packets, their physical rows, and outputs."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import shlex
import sys

from . import inc_subspace as worker,inc_subspace_design as design,inc_mlp_check as mlp
from .cohort import Sample
from .config import digest
from .inc_account import verify_source,table
from .inc_cascade import X_MANIFEST
from .inc_cascade_check import load,jobs
from .inc_fuse import require,read,sha,cohort
from .inc_gain_check import tokenizer,decode
from .runlog import write_json


def check(row,packet,base,prior,lm,q,arm,first,fp):
    s,model=packet["support"],packet["model"]
    sel=row["selection"]
    cells=packet["query_cells"]
    inp,template,pos,endpoint=mlp.packet(lm,model=="ad",q,cells)
    ref=list(packet["row_hashes"])
    ref[2]=packet["arms"][arm]
    require(row["key"]==[arm,q["question_id"]] and row["status"]=="passed" and
            row["test"]=="inc-subspace" and row["fingerprint"]==fp and row["arm"]==row["variant"]==arm and
            row["model"]==model and row["support"]==s and row["packet_sha256"]==packet["sha"] and
            row["source_sha256"]==packet["row_sha"],"B8 raw identity")
    require(row["input"]==inp and sel["query_cells"]==cells and sel["ref_anchors"]==design.POOL and
            sel["row_hashes"]==ref and sel["support"]==s and sel["support_view_id"]==packet["ref"]
            and sel["comparison"]==worker.comparison(model) and sel["template_sha256"]==template and
            sel["pos_sha256"]==pos and sel["endpoint"]==endpoint and len(sel["embeds_sha256"])==64,
            "B8 coordinates and rows")
    require(all(row[k]==base[k] for k in worker.KEEP if k not in ("answer","scores","margin")),"template drift")
    alias=next((a for a,r in prior.items() if r["selection"]["row_hashes"]==ref),None)
    require(row["alias"]==alias,"alias")
    for other in prior.values():
        same=other["selection"]["row_hashes"]==ref
        require(same==(other["selection"]["embeds_sha256"]==sel["embeds_sha256"]),"packed input drift")
    expected=("replay" if first else "reuse") if arm=="a" else ("alias" if alias else "new")
    source=base if arm=="a" else prior.get(alias)
    require(row["origin"]==expected and row["seconds"]>=0 and
            (expected not in ("alias","reuse") or row["seconds"]==0),"generation provenance")
    if source is not None:
        require(all(row[k]==source[k] for k in worker.KEEP) and
                source["selection"]["embeds_sha256"]==sel["embeds_sha256"],"replay changed")
    return decode(row,q,lm)


def validate(root,stage,out):
    require(__debug__ and out.parent==root/"summary" and not out.exists(),"fresh output")
    proof={}
    sample=Sample(root/"dataset")
    pairs,_,manifest=cohort(sample.data,proof)
    require(manifest==sample.manifest_sha256==X_MANIFEST and len(pairs)==360,"dataset")
    inventory,audit=worker.index(root)
    base=root/"summary/subspace-design"
    proof[str(base/"audit.json")]=digest(base/"audit.json")
    for name,signature in audit["sha"].items():
        proof[str(base/name)]=digest(base/name)
        require(proof[str(base/name)]==signature,"modified design")
    index,_,_=design.parents(root,pairs,proof)
    for key,z in inventory.items():
        require(all(z[k]==v for k,v in index[key].items()),"design join to M7")
    models=[k for k in design.MODELS if audit["gate"][k]]
    require(models,"no authorized projector")
    lms={m:tokenizer(m) for m in models}
    accepted=worker.parents(root,[z for z in inventory.values() if z["model"] in models])
    spec=load(root/f"config/{stage}.queue.json",proof)
    snap=verify_source(root,stage,spec)
    proof[str(root/f"provenance/{stage}/source.tar.gz")]=snap["tar_sha256"]
    rows,seen=[],set()
    with (base/"rows.bin").open("rb") as values:
        for folder,part,s,files,cmd in jobs(root,stage,X_MANIFEST,proof,"e002.inc_subspace"):
            header=folder/"provenance/subspace.json"
            meta=load(header,proof)
            model=meta["model"]
            require(model in models and len(cmd)==9 and dict(zip(cmd[1::2],cmd[2::2],strict=True))==
                    {"--source":str(sample.run),"--pairs":str(folder/"pairs.json"),"--model":model,"--support":s},
                    "worker args")
            require(meta==worker.metadata(sample.run,folder/"pairs.json",model,s,files),"source config")
            fp=proof[str(header)]
            worker_meta=load(folder/"logs/latest.json",proof)
            entry=json.loads(read(folder/"logs/timing.jsonl",proof).splitlines()[-1])
            answer_file=folder/"answers/subspace.jsonl"
            raw=read(answer_file,proof).splitlines()
            require(entry["event"]=="end" and entry["status"]=="passed" and entry["name"]=="inc-subspace"
                    and entry["fingerprint"]==fp and entry["pid"]==worker_meta["pid"] and
                    entry["notes"]=={"answers":proof[str(answer_file)],"n":len(raw)}
                    and len(raw)==len(part)*10,"ledger")
            counts=Counter(records=len(raw),pairs=len(part))
            stream=iter(enumerate(raw,1))
            for pid in part:
                require((model,s,pid) not in seen,"shard overlap")
                seen.add((model,s,pid))
                pair=pairs[pid]
                for role,item in sample.sides(pair):
                    view=item["view_id"]
                    key=model,s,view
                    packet=inventory[key]
                    prior={}
                    design.read_rows(root,values,packet)
                    q=sample.by_question[view+"::binary"]
                    for a in design.ARMS:
                        j,b=next(stream)
                        r=json.loads(b)
                        data=check(r,packet,accepted[key],prior,lms[model],q,a,pid==part[0],fp)
                        counts[r["origin"]]+=1
                        if r["origin"] in ("new","replay"):
                            counts["generations"]+=1
                            counts["generated_tokens"]+=data["steps"]
                        prior[a]=r
                        rows.append(dict(model=model,support=s,arm=a,pair_id=pid,view_id=view,ref=packet["ref"],
                            role=role,product=pair["product"],camera=pair["camera"],batch=pair["batch"],
                            code=pair["code"],bin=pair["bin"],origin=r["origin"],shard=folder.name,line=j,
                            row_sha=sha(b),packet_sha=packet["sha"],parent_sha=packet["row_sha"],**data))
            require(next(stream,None) is None and all(entry["counts"][k]==v for k,v in counts.items()),"counts")
    require(seen==set(product(models,design.SUPPORTS,pairs)) and len(rows)==10*len(seen),"coverage")
    out.mkdir()
    table(out/"cases.csv",rows)
    counts=dict(Counter(r["origin"] for r in rows))
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),manifest=manifest,source=str(sample.run),
            stage=stage,n=len(pairs),models=models,inputs=proof,counts=counts,
            module=digest(__file__),sha={"cases.csv":digest(out/"cases.csv")},
            scope="Frozen M7 a, r support, p reversed, s self, f same-camera foreign support. "
                  "Only held BF16 query rows change, no extra vision pass."))
    print(out,models,len(rows),counts)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--stage",default="subspace01")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    validate(a.root.resolve(),a.stage,a.out.resolve())
