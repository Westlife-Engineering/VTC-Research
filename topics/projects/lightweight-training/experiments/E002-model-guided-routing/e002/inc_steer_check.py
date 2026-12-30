"""C7. Recover the physical plan, rotate from saved bytes and verify every packed input."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import shlex
import sys

import numpy as np
import torch

from . import inc_cascade_check as c,inc_terminal_check as tm,inc_score
from . import inc_steer as w,inc_steer_op as op
from .cohort import view_key
from .config import digest
from .inc_account import table,verify_source
from .inc_fuse import read,require
from .runlog import tensor_digest,write_json


def cached(root,s,v,entry,obj,proof):
    path = root/"cache"/("features" if s=="R1" else "features-r2")/"qwen"/(view_key(v)+".pt")
    proof[str(path)] = digest(path)
    x = torch.load(path,weights_only=True,map_location="cpu",mmap=True)
    require(x["support_view_id"]==entry["ref"] and x["support"]==s and x["view_id"]==v and
            x["manifest"]==w.X_MANIFEST and x["image"]==obj["image_sha256"] and
            x["pixels_sha256"]==entry["query_pixels"] and x["ref_z"]==entry["ref_z_sha"] and
            tensor_digest(x["z"])==entry["query_sha"],"cache binding")
    plan = op.plan(torch.stack([x["dev"][x["taps"].index(t)] for t in (16,24)]))
    require(sorted(plan["order"])==entry["query_cells"],"control selection")
    return plan


def shard(root,folder,part,s,files,cmd,proof):
    cfg = folder/"provenance/steer.json"
    require(cmd==["e002.inc_steer","--source",str(root/"dataset"),"--pairs",str(folder/"pairs.json"),
                  "--support",s] and c.load(cfg,proof)==w.header(root/"dataset",folder/"pairs.json",s,files),
            "configuration")
    fp = proof[str(cfg)]
    stats = json.loads(read(folder/"logs/timing.jsonl",proof).splitlines()[-1])
    latest = c.load(folder/"logs/latest.json",proof)
    require(stats["event"]=="end" and stats["name"]==w.TEST and stats["status"]=="passed" and
            latest["pid"]==stats["pid"] and latest["code"]==0 and stats["fingerprint"]==fp,"worker")
    raw,cert,tape = folder/"answers/steer.jsonl",folder/"provenance/items.jsonl",folder/"provenance/rotation.bin"
    for f in (raw,cert,tape):
        proof[str(f)] = digest(f)
    require(tape.stat().st_size==len(part)*2*op.BYTES and
            stats["notes"]==dict(n=stats["counts"]["generations"],answers=proof[str(raw)],
                                certificates=proof[str(cert)],rotation=proof[str(tape)]),"shard")
    return fp,stats["counts"],cert,raw,tape


def physical(summary,z,tape,entry,questions,head,plan):
    require(z["status"]=="passed" and z["key"]==[head["view_id"]] and z["model"]=="qwen" and
            z["ref"]==entry["ref"] and all(z[k]==x for k,x in head.items()) and z["row_sha"]==entry["row_sha"]
            and set(z["questions"])=={q["question_id"] for q in questions},"receiver")
    info = z["trace"]
    require(info["design"]==plan and info["offset"]==tape.tell() and
            info["rows"]["a"]==entry["row_hashes"][2],"C7 geometry")
    for tag,a,b in (("query","query_pixels","query_sha"),("ref","ref_pixels","ref_z_sha")):
        sig = info[tag]
        w.vision.check_trace(sig["trace"],False,plan["target"],[plan["place"]])
        require(sig["pixels"]==entry[a] and sig["z"]==entry[b]==sig["trace"]["trials"][0]["hashes"]["a"]["z"],
                "natural full-grid witness")
    _,repeat = op.rotate(tape.read(op.BYTES))
    require(all(info[k]==v for k,v in repeat.items()),"recompute orthogonal writes")
    base = {k:head[k] for k in ("view_id","pair_id","role","support")}
    summary["plan"].append(dict(base,target=len(plan["target"]),core=len(plan["core"]),n_u=len(plan["readable"]),
                                mismatch=plan["border"],orthogonality=info["orthogonality"],low=info["low"]))
    for k,d in info["dose"].items():
        summary["doses"].append(dict(base,arm=k,**info["projection"][k[0]],**d))
    for k,d in info["cosine"].items():
        summary["cosines"].append(dict(base,arm=k,**d))


def geometry(data):
    for source in ("plan","doses","cosines"):
        groups = defaultdict(list)
        for z in data[source]:
            groups[z["support"],z["role"],z.get("arm","")].append(z)
        for (s,r,a),group in sorted(groups.items()):
            require(len(group)==360,"physical count")
            for k,x in group[0].items():
                if isinstance(x,(float,int)):
                    v = np.array([z[k] for z in group])
                    require(np.isfinite(v).all(),"invalid dose")
                    yield dict(source=source,support=s,role=r,arm=a,metric=k,n=len(group),
                               mean=float(v.mean()),minimum=float(v.min()),maximum=float(v.max()))


def audit(root):
    stage = "steer01"
    proof = {}
    sample = w.Sample(root/"dataset")
    pairs,_,h = c.cohort(root/"dataset/data",proof)
    require(h==w.X_MANIFEST==sample.manifest_sha256,"X cohort")
    entries,raw_m7,_,short = tm.parents(root,sample,proof)
    spec = c.load(root/f"config/{stage}.queue.json",proof)
    snap = verify_source(root,stage,spec)
    proof[str(root/f"provenance/{stage}/source.tar.gz")] = snap["tar_sha256"]
    module = "e002.inc_steer"
    require(len(spec["jobs"])==16 and all(j["cmd"][0]==module for j in spec["jobs"]),"stage")
    lm = tm.tokenizer("qwen")
    summary,preds = defaultdict(list),defaultdict(dict)
    total,seen = Counter(),set()
    for folder,part,s,files,cmd in c.jobs(root,stage,h,proof,module):
        fp,counts,cert,raw,tape = shard(root,folder,part,s,files,cmd,proof)
        used = Counter(pairs=len(part))
        with cert.open("rb") as docs,raw.open("rb") as stream,tape.open("rb") as binary:
            for i in part:
                require((i,s) not in seen,"duplicate")
                seen.add((i,s))
                for role,obj in sample.sides(pairs[i]):
                    v = obj["view_id"]
                    entry = entries["qwen",s,v]
                    require(entry["ref"]==pairs[i]["support"][s],"support")
                    head = dict(view_id=v,pair_id=i,role=role,support=s,image=obj["image_sha256"],fingerprint=fp)
                    z = json.loads(next(docs))
                    questions = sample.questions_of(v)
                    plan = cached(root,s,v,entry,obj,proof)
                    physical(summary,z,binary,entry,questions,head,plan)
                    for q in questions:
                        key = q["question_id"]
                        answers = tm.read_out(q,entry,raw_m7["qwen",s,v],short,lm,z,i==part[0],stream,fp,used,
                                              arms=w.ARMS,test=w.TEST,rows_key="trace")
                        for a,x in answers.items():
                            require(key not in preds[s,a],"duplicate answer")
                            preds[s,a][key] = x
                    used.update(w.counts(plan))
            require(not any(f.read(1) for f in (docs,stream,binary)) and dict(used)==counts,"ledger")
        summary["workers"].append(dict(support=s,shard=folder.name,**used))
        total.update(used)
    require(len(seen)==720 and len(preds)==2*len(w.ARMS) and
            all(set(x)==set(sample.by_question) and len(x)==2128 for x in preds.values()),"coverage")
    summary["geometry"] = list(geometry(summary))
    for s in c.SUPPORTS:
        geo = {v:entries["qwen",s,v]["query_cells"] for v in sample.items}
        for a in w.ARMS:
            main,each,products = inc_score.metrics(a,preds[s,a],pairs,sample.items,geo)
            require(main["budget"]=="16+12" and len(each)==360,"budget")
            head = dict(model="qwen",support=s)
            summary["main"].append(dict(tm.pooled(main),**head))
            summary["products"].extend(dict(tm.pooled(z),**head) for z in products)
            summary["cases"].extend(dict(tm.pooled(z),**head,batch=pairs[i]["batch"]) for i,z in each.items())
    return proof,total,summary


def save(root,out):
    require(__debug__ and out==root/"summary/steer" and not out.exists(),"new C7 result")
    torch.set_num_threads(1)
    proof,count,result = audit(root)
    out.mkdir()
    for k,rows in result.items():
        table(out/(k+".csv"),rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),root=str(root),manifest=w.X_MANIFEST,
        n=360,stage="steer01",inputs=proof,counts=dict(count),module=digest(__file__),
        modules={str(m.__file__):digest(m.__file__) for m in (w,op,w.vision,w.v6,w.tm,tm,tm.base,inc_score,c)},
        sha={f.name:digest(f) for f in out.glob("*.csv")},
        scope="Native full-grid diagnostics. Scores recomputed live; verify against per-image X cache. "
              "Saved actual BF16 rows and FP64 means, not raw hidden states. Same M7 layout. "
              "The paired estimation refits normal cutoffs within batch."))
    print(out,dict(count),{k:len(z) for k,z in result.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    save(**vars(p.parse_args()))
