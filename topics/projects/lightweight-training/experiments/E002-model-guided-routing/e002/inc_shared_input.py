"""U1. A complete camera in each product. Query ranks and all original answer sources are frozen."""
import argparse
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
import shlex
import sys

import torch

from . import inc_gain, inc_rank, signals
from .cohort import Sample,view_key
from .config import EXP, digest
from .inc_account import table
from .inc_cascade import X_MANIFEST
from .inc_fuse import cohort, read, require, sha
from .questions import reordered
from .runlog import tensor_digest,write_json

TARGETS=("b","t","l","ts","ls")
ROLES=("normal","visible")
SUPPORTS=("R1","R2")
SHORT=inc_gain.PARENTS["qwen"][1]
KIND={"b":"binary","t":"type","l":"location"}


def population(sample):
    cameras=defaultdict(set)
    for p in sample.pairs:
        cameras[p["product"]].add(p["camera"])
    chosen={a:min(group,key=lambda b:sha(f"U1-{a}-{b}".encode("ascii"))) for a,group in cameras.items()}
    groups=defaultdict(list)
    excluded=[]
    for p in sample.pairs:
        if chosen[p["product"]]!=p["camera"]:
            continue
        counts=[{q["kind"] for q in sample.questions_of(p[role]["view_id"])} for role in ROLES]
        if counts!=[set(KIND.values())]*2:
            require(counts==[set(KIND.values()),{"binary","type"}],"extra missing question")
            excluded.append(p["pair_id"])
            continue
        groups[p["product"]].append(p["pair_id"])
    plan={}
    for ids in groups.values():
        ids.sort()
        require(len(ids) in (3,4),"incomplete camera")
        plan.update(zip(ids,ids[1:]+ids[:1],strict=True))
    require(len(cameras)==len(groups)==18 and len(plan)==len(set(plan.values()))==62
            and len(excluded)==10 and sample.manifest_sha256==X_MANIFEST,"U1 cohort")
    return plan,chosen,sorted(excluded)


def questions(sample,view):
    src={z["kind"]:z for z in sample.questions_of(view)}
    d={k:src[v] for k,v in KIND.items()}
    for k in ("t","l"):
        old=d[k]
        new=reordered(old)
        require(old["truth_letter"]!=new["truth_letter"] and
                new["menu"][new["truth_letter"]]==old["truth_semantic"],"menu shift")
        d[k+"s"]=dict(new,question_id=old["question_id"],asked_id=new["question_id"])
    return d


def parents(root,sample,s,plans,proof):
    path=root/"summary/short/audit.json"
    audit=json.loads(read(path,proof))
    require(proof[str(path)]==SHORT and audit["manifest"]==X_MANIFEST,"short parent")
    result={}
    arm,variant=("core12.pool","base") if s=="R1" else ("core12.pool","r2")
    for name,z in audit["shards"].items():
        src=Path(name)
        if src.parents[2].name!="short01" or not src.parents[1].name.startswith("short"+s+"-"):
            continue
        require(src.resolve()==src and src.parents[3]==root/"work","parent path")
        raw=read(src,proof)
        require(sha(raw)==z["sha256"],"short answers")
        for i,b in enumerate(raw.splitlines(),1):
            if arm.encode() not in b:
                continue
            val=json.loads(b)
            if val["arm"]!=arm or val["pair_id"] not in plans:
                continue
            key=val["question_id"]
            q=sample.by_question[key]
            require(val["key"]==[arm,variant,key] and val["asked_id"]==key and val["support"]==s
                    and val["status"]=="passed" and val["body_sha256"]==sha(q["body"].encode()) and
                    key not in result,"native parent")
            result[key]=val,dict(shard=src.parents[1].name,line=i,row_sha=sha(b))
    require(len(result)==6*len(plans),"complete parental crossing")
    return result


def order(root,sel,s,view,proof):
    path=root/"cache"/("features" if s=="R1" else "features-r2")/"qwen"/(view_key(view)+".pt")
    require(str(path)==sel["source"],"unidentified cache")
    raw=read(path,proof)
    require(sha(raw)==sel["source_hash"],"changed visual features")
    x=torch.load(BytesIO(raw),map_location="cpu",weights_only=True)
    require(x["view_id"]==view and x["support"]==s and x["support_view_id"]==sel["support_view_id"]
            and x["manifest"]==X_MANIFEST and tuple(x["taps"])==tuple(inc_rank.TAPS),"wrong support")
    top=signals.topk_stable(inc_rank.agree(x),12)
    cells=sorted(top)
    require(cells==sel["query_cells"] and sel["row_hashes"][2]==tensor_digest(x["z"][cells]),
            "query order or cells")
    return [cells.index(i) for i in top]


def build(root,sample,proof):
    pairs,_,manifest=cohort(sample.data,proof)
    require(manifest==X_MANIFEST,"X")
    plan,chosen,excluded=population(sample)
    rows=[]
    for s in SUPPORTS:
        parent=parents(root,sample,s,plan,proof)
        for i,donor in sorted(plan.items()):
            p=pairs[i]
            for role in ROLES:
                v=p[role]["view_id"]
                qs=questions(sample,v)
                base={k:parent[qs[k]["question_id"]] for k in KIND}
                sel=base["b"][0]["selection"]
                require(all(all(a["selection"][k]==sel[k] for k in ("source_hash","row_hashes",
                         "support_view_id","ref_anchors","query_cells")) for a,b in base.values()),
                         "tasks do not share rows")
                rows.append(dict(support=s,pair_id=i,donor_id=donor,view_id=v,donor_view=pairs[donor][role]["view_id"],
                    product=p["product"],camera=p["camera"],batch=p["batch"],role=role,bin=p["bin"],code=p["code"],
                    support_view_id=sel["support_view_id"],cells=sel["query_cells"],order=order(root,sel,s,v,proof),
                    row_hashes=sel["row_hashes"],parents={k:b for k,(a,b) in base.items()}))
    return rows,chosen,excluded


def index(root):
    base=root/"summary/shared-input"
    meta=json.loads((base/"audit.json").read_bytes())
    raw=(base/"inputs.jsonl").read_bytes()
    require(meta["manifest"]==X_MANIFEST and meta["module"]==digest(__file__)
            and sha(raw)==meta["sha"]["inputs.jsonl"],"U1 input provenance")
    rows={(z["support"],z["view_id"]):z for z in map(json.loads,raw.splitlines())}
    require(len(rows)==248,"U1 rows")
    return rows


def eligible_ids(root):
    return sorted({z["pair_id"] for z in index(root).values()})


def run(root,out):
    root,out=root.resolve(strict=True),out.resolve()
    require(__debug__ and out==root/"summary/shared-input" and not out.exists(),"fresh out")
    proof={}
    rows,chosen,excluded=build(root,Sample(root/"dataset"),proof)
    out.mkdir()
    with (out/"inputs.jsonl").open("x") as f:
        for z in rows:
            print(json.dumps(z,sort_keys=True,ensure_ascii=False),file=f)
    table(out/"cohort.csv",[{k:v for k,v in z.items() if k in ("product","camera","batch","pair_id","donor_id",
          "code","bin")} for z in rows if z["role"]=="visible" and z["support"]=="R1"])
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),manifest=X_MANIFEST,source=str(root/"dataset"),
        n=62,assignments=chosen,excluded=excluded,module=digest(__file__),inputs=proof,
        sha={k:digest(out/k) for k in ("cohort.csv","inputs.jsonl")}))
    print(out,len(rows),len(index(root)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(**vars(p.parse_args()))
