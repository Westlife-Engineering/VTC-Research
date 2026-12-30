"""S10. Restore endpoint controls and verify propagation on a reciprocal graph of physical masks."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import shlex
import sys

import numpy as np
import torch

from . import inc_cascade_check as c, inc_gain_check as gain, inc_isolate_check as iso
from . import inc_restore as w, inc_subspace as b8
from .cohort import Sample
from .config import digest
from .inc_account import table,verify_source
from .inc_fuse import read,require,sha
from .runlog import tensor_digest,write_json

HASH = re.compile("[0-9a-f]{64}")


def parents(root,graph,proof):
    """S9: a dense stock control and five restricted U paths. M7: the original 28 rows."""
    meta = c.load(root/"summary/isolate/audit.json",proof)
    require(meta["manifest"]==c.X_MANIFEST and meta["n"]==351 and meta["effective"] and
            meta["source"]==str(root/"dataset") and meta["stage"]=="isolate01","S9 source")
    raw,old = {},{}
    for path,record in meta["shards"].items():
        f = Path(path)
        require(f.resolve()==f and f.parents[2]==root/"work/isolate01","S9 path")
        cert = f.parents[1]/"provenance/separation.jsonl"
        require(digest(f)==record["sha256"] and digest(cert)==record["certificates"],"S9 records")
        proof[str(f)],proof[str(cert)] = record["sha256"],record["certificates"]
        m,s = record["model"],record["support"]
        for z in map(json.loads,cert.read_bytes().splitlines()):
            key = m,s,z["view_id"]
            require(key not in old and z["model"]==m and z["support"]==s and
                    z["status"]=="passed" and z["fingerprint"]==record["metadata"],"S9 trace")
            old[key] = z
        with f.open("rb") as records:
            for line in records:
                z = json.loads(line)
                if z["arm"]!=("ad" if m=="ad" else "full"):
                    continue
                key = m,s,z["view_id"]
                tag = "d" if z["variant"]=="00" else "u"
                a = "a" if tag=="d" else z["variant"]
                require(z["support"]==s and z["model"]==m and key in old and z["status"]=="passed" and
                        z["test"]=="inc-isolate" and z["key"]==[z["arm"],z["variant"],z["view_id"]+"::binary"]
                        and z["fingerprint"]==record["metadata"] and (key,tag,a) not in raw,"S9 input")
                # S9 stores the role on each generation, not on the tower certificate.
                require(z["role"] in c.SIDES and old[key].setdefault("role",z["role"])==z["role"],"S9 role")
                raw[key,tag,a] = z
    require(len(old)==2808 and len(raw)==len(old)*6,"S9 coverage")
    entries,design = b8.index(root)
    folder = root/"summary/subspace-design"
    checked = c.load(root/"summary/subspace-proof/audit.json",proof)
    require(c.load(folder/"audit.json",proof)==design and checked["inputs"][str(folder/"audit.json")]==
            proof[str(folder/"audit.json")] and checked["packets"]==2880 and
            sha(read(folder/"inputs.jsonl",proof))==design["sha"]["inputs.jsonl"],"M7 index")
    m7 = c.load(root/"summary/mlp/audit.json",proof)
    prior = b8.parents(root,[entries[k] for k in old])
    for k,row in prior.items():
        m,s,v = k
        path = root/"work/mlp01"/entries[k]["shard"]/"answers/mlp.jsonl"
        if str(path) not in proof:
            proof[str(path)] = digest(path)
            require(proof[str(path)]==m7["inputs"][str(path)],"M7 record")
        raw[k,"k","a"] = dict(row,variant="a",status="passed",model=m,support=s)
        require(entries["qwen",s,v]["query_cells"]==entries[k]["query_cells"],"matched selector")
        require((row["pair_id"],s) in graph and old[k]["pair_id"]==row["pair_id"],"graph mismatch")
    require(len(raw)==7*len(old),"parents")
    return entries,old,raw


def verify_item(z,entry,maps,old,item,role,fp):
    i = maps[0]["pair_id"]
    m,s,v = (entry[k] for k in ("model","support","view_id"))
    require(z["model"]==m and z["role"]==role and z["view_id"]==v==item["view_id"] and z["key"]==[v]
        and z["pair_id"]==i and z["support"]==s and z["fingerprint"]==fp
        and z["image"]==item["image_sha256"] and z["status"]=="passed" and
        z["ref"]==maps[0]["support_id"]==entry["ref"] and z["m7"]==entry["row_sha"] and
        z["ref_z"]==entry["ref_z_sha"] and all(entry[k]==z[k] for k in ("ref_pixels","query_pixels")),
        "item and M7 source")
    trace = z["trace"]
    places = [d["placebo"] for d in maps]
    w.vision.check_trace(trace,m=="ad",maps[0]["truth"],places)
    require(all(z[k]==old[k] for k in ("role","pair_id","view_id","ref","query_pixels","ref_pixels","ref_z"))
        and old["truth"]==maps[0]["truth"] and old["placebo"]==places[0] and
        old["readable"]==maps[0]["readable"] and old["trace"]==trace["trials"][0]
        and old["trace"]["hashes"]["a"]["z"]==entry["query_sha"],"S9 physical replay")
    require([d["peer"] for d in z["trials"]]==[d["peer"] for d in maps],"graph order")
    return w.vision.counts(m=="ad",places)


def coordinates(route,mapping,chosen):
    cells = {"k":chosen,"d":gain.ALL,"u":mapping["readable"]}[route]
    anchors = gain.POOL if route=="k" else gain.ALL
    work = [6*(c//96)+(c%24)//4 for c in cells]
    t = sum(i in mapping["truth"] for i in work)
    p = sum(i in mapping["placebo"] for i in work)
    return cells,anchors,dict(u=len(cells)-t-p,t=t,p=p)


def splice_check(d,frame,entry,used):
    hs = frame["hashes"]
    planned = d["arms"]
    require(set(planned)==set(w.ARMS),"arm coverage")
    a = planned["a"]["rows"]
    require(a["full"]==entry["query_sha"]==hs["a"]["z"] and a["chosen"]==entry["row_hashes"][2],
            "restored identity")
    for k,row in planned.items():
        z = row["rows"]
        require(set(z)=={"full","chosen","exposed","fixed"} and z["fixed"]==a["fixed"] and
                all(HASH.fullmatch(x) for x in z.values()),"fixed rows")
        require(set(row["answers"])==set(w.ROUTES),"route coverage")
        if k!="a":
            bits = int(frame["delta"][k]["z"]["bitmap"],16)
            if bits:
                require(a["exposed"]!=z["exposed"] and a["full"]!=z["full"],"silent intervention")
            if any(bits & (1<<c) for c in entry["query_cells"]):
                require(a["chosen"]!=z["chosen"],"unchanged short readout")
        require((z["exposed"]==a["exposed"])==(z["full"]==a["full"]) and
                (used or a["chosen"]==z["chosen"]),"direct rows changed")


def read_out(q,m,s,entry,maps,z,lm,old,first,stream,fp,count,physical):
    k = m,s,q["view_id"]
    prior,by,reverse = {},{},{}
    for d,f,g in zip(z["trials"],z["trace"]["trials"],maps,strict=True):
        peer = g["peer"]
        inputs = {}
        for r in w.ROUTES:
            cells,anchors,dose = coordinates(r,g,entry["query_cells"])
            inp,template,pos,end = iso.packet(lm,m=="ad",q,anchors,cells)
            inputs[r] = cells,anchors,dose,inp,template,pos,end
        splice_check(d,f,entry,inputs["k"][2]["u"])
        sig = tuple(g["placebo"])
        require(physical.setdefault(sig,d["arms"]["a"]["rows"])==d["arms"]["a"]["rows"],"repeated mask")
        for a in w.ARMS:
            part = d["arms"][a]
            for r in w.ROUTES:
                cells,anchors,dose,inp,template,pos,end = inputs[r]
                key = peer,r,a,q["question_id"]
                link = part["answers"][r]
                vh = part["rows"][{"u":"exposed","d":"full","k":"chosen"}[r]]
                rh = entry["row_hashes"][0] if r=="k" else entry["ref_z_sha"]
                rows = [rh,tensor_digest(torch.tensor(anchors)),vh,tensor_digest(torch.tensor(cells))]
                sel = link["selection"]
                emb = sel["embeds_sha256"]
                require(HASH.fullmatch(emb) and sel==dict(support=s,support_view_id=entry["ref"],row_hashes=rows,
                    template_sha256=template,pos_sha256=pos,endpoint=end,embeds_sha256=emb),"actual readout")
                require(physical.setdefault((sig,a,r),sel)==sel,"duplicate masks changed")
                same = prior.get(tuple(rows))
                prior.setdefault(tuple(rows),key)
                require(reverse.setdefault((template,pos,emb),rows)==rows,"collision")
                if same:
                    require(by[same][1]==sel,"alias mismatch")
                canonical = not peer and (r=="u" or a=="a")
                parent = old[k,r,a] if canonical else None
                if canonical:
                    require(parent["input"]==inp and parent["selection"]["query_cells"]==cells and
                        parent["selection"]["ref_anchors"]==anchors and
                        all(parent["selection"][field]==v for field,v in sel.items()),"source input mismatch")
                source = "alias" if same else (("replay" if first else "reuse") if canonical else "new")
                require(link==dict(selection=sel,origin=source,alias=list(same) if same else None),
                        "duplicate or replay policy")
                count[source]+=1
                if source in ("new","replay"):
                    row = json.loads(next(stream))
                    require(row["key"]==list(key) and row["variant"]==a and row["model"]==m and row["arm"]==r
                        and row["peer"]==peer and row["status"]=="passed" and row["test"]=="inc-restore" and
                        row["origin"]==source and row["fingerprint"]==fp and row["support"]==s and
                        row["selection"]==sel and row["input"]==inp and 0<=row["seconds"]<np.inf and
                        row["asked_id"]==row["question_id"]==q["question_id"] and
                        row["small_batch"]==q["small_batch"] and row["defect_code"]==q["defect_code"],"new answer")
                    count.update(generations=1,tokens=row["answer"]["steps"])
                else:
                    row = by[same][0] if same else parent
                if parent is not None:
                    require(all(row[x]==parent[x] for x in b8.KEEP),"S9 or M7 answer changed")
                by[key] = row,sel
                yield peer,r,a,gain.decode(row,q,lm),dose,source


def shard(root,folder,part,s,files,cmd,proof):
    path = folder/"provenance/restore.json"
    cfg = c.load(path,proof)
    fp = proof[str(path)]
    m = cfg["model"]
    require(m in w.MODELS and len(cmd)==9 and dict(zip(cmd[1::2],cmd[2::2],strict=True))==
        {"--source":str(root/"dataset"),"--pairs":str(folder/"pairs.json"),"--support":s,"--model":m}
        and cfg==w.header(root/"dataset",folder/"pairs.json",s,m,files),"configuration")
    stats = json.loads(read(folder/"logs/timing.jsonl",proof).splitlines()[-1])
    latest = c.load(folder/"logs/latest.json",proof)
    require(stats["event"]=="end" and stats["name"]=="inc-restore" and stats["status"]=="passed" and
            latest["pid"]==stats["pid"] and latest["code"]==0 and stats["fingerprint"]==fp,"worker")
    raw = folder/"answers/restore.jsonl"
    cert = folder/"provenance/items.jsonl"
    for f in (raw,cert):
        proof[str(f)] = digest(f)
    require(stats["notes"]==dict(n=stats["counts"]["generations"],answers=proof[str(raw)],
            certificates=proof[str(cert)]),"log integrity")
    return m,fp,stats["counts"],cert,raw


def audit(root,stage):
    proof = {}
    sample = Sample(root/"dataset")
    pairs,groups,h = c.cohort(root/"dataset/data",proof)
    require(h==c.X_MANIFEST==sample.manifest_sha256 and len(groups)==720,"X manifest")
    graph = w.design.index(root)
    design = c.load(root/"summary/restore-input/audit.json",proof)
    require(sha(read(root/"summary/restore-input/inputs.jsonl",proof))==design["sha"]["inputs.jsonl"],"graph")
    spec = c.load(root/f"config/{stage}.queue.json",proof)
    snap = verify_source(root,stage,spec)
    proof[str(root/f"provenance/{stage}/source.tar.gz")] = snap["tar_sha256"]
    require(all(j["cmd"][0]=="e002.inc_restore" for j in spec["jobs"]),"mixed stage")
    entries,old,raw = parents(root,graph,proof)
    lms = {m:gain.tokenizer(m) for m in w.MODELS}
    total = Counter()
    seen = set()
    outputs = []
    parsers = defaultdict(Counter)
    for folder,part,s,files,cmd in c.jobs(root,stage,h,proof,"e002.inc_restore"):
        model,fp,counts,cert,data = shard(root,folder,part,s,files,cmd,proof)
        ns = len({pairs[i]["support"][s] for i in part})
        count = Counter(pairs=len(part),supports=ns,ref_tower=ns*int(model!="ad"))
        with cert.open("rb") as proofs, data.open("rb") as stream:
            for i in part:
                require((i,s) in graph and (model,s,i) not in seen,"unknown or duplicate")
                seen.add((model,s,i))
                pair,maps = pairs[i],graph[i,s]
                parsed = {}
                for role,obj in sample.sides(pair):
                    v = obj["view_id"]
                    q = sample.by_question[v+"::binary"]
                    k = model,s,v
                    z = json.loads(next(proofs))
                    count.update(verify_item(z,entries[k],maps,old[k],sample.items[v],role,fp))
                    count.update(queries=1,tests=len(maps)*len(w.ROUTES)*len(w.ARMS))
                    side = c.SIDES[role].upper()
                    for peer,r,a,row,dose,src in read_out(q,model,s,entries[k],maps,z,lms[model],raw,
                                                        i==part[0],stream,fp,count,{}):
                        key = peer,r,a,side
                        require(key not in parsed,"duplicate answer")
                        parsed[key] = row,dose,src
                        book = parsers[model,s,"swap" if peer else "original",r,a,side]
                        book.update(n=1,tie=row["tie"],changed_tie=row["changed_tie"])
                        for kind in ("pred","strict","period","library"):
                            book[kind+"_"+(row[kind] or "invalid")]+=1
                for g in maps:
                    require(all(g[k]==pair[k] for k in ("product","camera","code","bin","batch")),"pair labels")
                    for r in w.ROUTES:
                        for a in w.ARMS:
                            record = {k:g[k] for k in ("pair_id","peer","product","camera","batch","code","bin",
                                                       "n_t","n_p")}
                            record.update(model=model,support=s,route=r,arm=a,shard=folder.name)
                            for tag in ("V","N"):
                                row,dose,src = parsed[g["peer"],r,a,tag]
                                record[tag.lower()] = row["m"]
                                record[tag+"_origin"] = src
                                record.update({tag+"_"+k:v for k,v in dose.items()})
                                record.update({tag+"_"+k:row[k] for k in ("yes","invalid","tie","changed_tie")})
                            outputs.append(record)
            require(not proofs.read(1) and not stream.read(1) and dict(count)==counts,"ledger or trailing records")
        total.update(count)
    require(len(seen)==1404 and len(outputs)==4*(351+486)*15 and total["tests"]==2*len(outputs),"coverage")
    summaries = []
    for (m,s,g,r,a,t),row in sorted(parsers.items()):
        item = dict(model=m,support=s,method=g,route=r,arm=a,role=t)
        for p in ("pred","strict","period","library"):
            item.update({p+"_"+value:row[p+"_"+value] for value in ("Yes","No","invalid")})
            require(sum(item[p+"_"+v] for v in ("Yes","No","invalid"))==row["n"],"decoder")
        summaries.append(dict(item,n=row["n"],tie=row["tie"],changed_tie=row["changed_tie"]))
    return proof,total,outputs,summaries


def save(root,stage,out):
    require(__debug__ and stage=="restore01" and out==root/"summary/restore" and not out.exists(),"fresh")
    proof,total,outputs,summaries = audit(root,stage)
    out.mkdir()
    table(out/"cases.csv",outputs)
    table(out/"parsers.csv",summaries)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),root=str(root),manifest=c.X_MANIFEST,
        stage=stage,n=351,edges=243,counts=dict(total),inputs=proof,module=digest(__file__),
        modules={str(m.__file__):digest(m.__file__) for m in (w,w.design,w.vision,iso,b8,gain,c)},
        sha={p.name:digest(p) for p in out.glob("*.csv")},
        scope="U-only, full and 28 rows. Restore T and P from the same image with global context. "
              "Original U always joined to S9. Full stock and short stock refer to S9 and M7 respectively. "
              "Swap counts directions at this stage. See restore-stats for edge effects. Diagnostic only."))
    print(out,len(outputs),len(summaries),dict(total))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--stage",default="restore01")
    p.add_argument("--out",required=True,type=Path)
    save(**vars(p.parse_args()))
