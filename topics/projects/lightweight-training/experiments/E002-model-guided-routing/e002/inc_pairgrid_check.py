"""Z4. Verify six physical paths, changed routing, tower invariants and three-question readouts."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import re
import shlex
import sys

import numpy as np
import torch

from . import inc_cascade_check as c, inc_pairgrid as w, inc_regrid_check as base, inc_score
from .cohort import Sample, view_key
from .config import digest
from .inc_account import table,verify_source
from .inc_attend_check import tokenizer
from .inc_crop_check import bases
from .inc_fuse import read,require,sha
from .inc_compact_check import packet, check_short
from .inc_regrid_stats import name
from .inc_subspace import KEEP
from .runlog import tensor_digest,write_json

MODES = w.MODES
HASH = re.compile("[0-9a-f]{64}")


def shard(root, folder, part, s, h, files, cmd, proof):
    path = folder/"provenance/pairgrid.json"
    doc = c.load(path,proof)
    fp = proof[str(path)]
    require(len(cmd)==7 and dict(zip(cmd[1::2],cmd[2::2],strict=True))==
        {"--source":str(root/"dataset"),"--pairs":str(folder/"pairs.json"),"--support":s} and
        doc==w.provenance(root/"dataset",h,s,folder/"pairs.json",files), "configuration")
    stats = json.loads(read(folder/"logs/timing.jsonl",proof).splitlines()[-1])
    latest = c.load(folder/"logs/latest.json",proof)
    require(stats["event"]=="end" and stats["name"]=="inc-pairgrid" and stats["status"]=="passed"
            and latest["pid"]==stats["pid"] and latest["code"]==0 and stats["fingerprint"]==fp,"worker")
    raw = read(folder/"answers/pairgrid.jsonl",proof)
    items = read(folder/"provenance/items.jsonl",proof)
    require(len(items.splitlines())==2*len(part) and stats["notes"]==
            {"answers":sha(raw),"certificates":sha(items),"n":len(raw.splitlines())},"shard")
    return fp,stats["counts"],map(json.loads,items.splitlines()),iter(raw.splitlines())


def check_sources(z,pools,chosen):
    q,r = z["view_id"],z["support_view"]
    for m in MODES:
        d = z["modes"][m]
        for k in ("ref","query"):
            hashes = z[k]["modes"][m]["hashes"]
            require(d["sources"][k]=={t:hashes[t] for t in w.TAPS},"wrong tower")
        key = q,m,tuple(d["cells"])
        require(pools.setdefault((r,m),d["rows"][:2])==d["rows"][:2] and
                chosen.setdefault(key,d["rows"][2:])==d["rows"][2:],"inconsistent selection bytes")


def controls(root,h,item,ref,old,z,proof):
    s,v = z["support"],z["view_id"]
    p = root/"cache"/("features" if s=="R1" else "features-r2")/"qwen"/(view_key(v)+".pt")
    proof[str(p)] = digest(p)
    sel = old["selection"]
    require(proof[str(p)]==sel["source_hash"] and sel["source"]==str(p)
            and sel["support_view_id"]==z["support_view"]==ref,"parent")
    f = torch.load(p,weights_only=True,map_location="cpu")
    require(f["manifest"]==h and f["support"]==s and f["image"]==item["image_sha256"]==z["image"]
            and f["view_id"]==v and f["pixels_sha256"]==z["query"]["pixels_sha256"] and f["support_view_id"]==ref
            and f["ref_z"]==z["ref"]["modes"]["a"]["hashes"]["z"] and
            tensor_digest(f["z"])==z["query"]["modes"]["a"]["hashes"]["z"], "original features")
    modes = z["modes"]
    require(set(modes)==set(MODES) and modes["a"]["rows"]==sel["row_hashes"],"original rows")
    signals = {m:base.route("a" if m=="a" else "b",modes[m],f if m=="a" else None) for m in MODES}
    require(signals["a"]["cells"]==sel["query_cells"],"control selector")
    return signals


def read_out(q,s,rid,first,modes,lm,old,stream,fp,count):
    key = q["question_id"]
    by,answers = {},{}
    for m in MODES:
        d = modes[m]
        cells = d["cells"]
        inp,template,pos,endpoint = packet(lm,q,cells)
        link = d["questions"][key]
        sel = link["selection"]
        want = dict(query_cells=cells,ref_anchors=base.ANCHORS,row_hashes=d["rows"],support=s,
                    support_view_id=rid,template_sha256=template,pos_sha256=pos,endpoint=endpoint)
        emb = sel["embeds_sha256"]
        require(HASH.fullmatch(emb) and sel==dict(want,embeds_sha256=emb), "packed input")
        alias = next((a for a in by if modes[a]["rows"]==d["rows"]),None)
        def packed(a):
            p = modes[a]["questions"][key]["selection"]
            return p["template_sha256"],p["pos_sha256"],p["embeds_sha256"]
        require(all((modes[a]["rows"]==d["rows"])==(packed(a)==packed(m)) for a in by),
                "full key for alias")
        origin = ("replay" if first else "reuse") if m=="a" else ("alias" if alias else "new")
        require(link==dict(selection=sel,origin=origin,alias=alias), "replay assignment")
        parent = old if m=="a" else by.get(alias)
        if m=="a":
            check_short(old,sel,key,inp,s)
        count[origin]+=1
        if origin in ("replay","new"):
            row = json.loads(next(stream))
            require(row["key"]==[c.ARM,m,key] and row["arm"]==c.ARM and row["mode"]==m
                    and row["origin"]==origin and row["fingerprint"]==fp and row["status"]=="passed"
                    and row["test"]=="inc-pairgrid" and row["variant"]==old["variant"]
                    and row["support"]==s and row["input"]==inp and row["selection"]==sel
                    and all(row[k]==old[k] for k in KEEP if k not in ("margin","scores","answer","input"))
                    and 0<=row["seconds"]<np.inf and "reused_from" not in row, "answer provenance")
            if parent is not None:
                require(all(row[k]==parent[k] for k in KEEP),"replay mismatch")
            count.update(generations=1,tokens=row["answer"]["steps"])
        else:
            require(parent is not None,"missing parent")
            row = parent
        by[m] = row
        answers[m] = base.decode(row,q,lm,endpoint)
    return answers


def process(root,stage):
    proof = {}
    pairs,groups,h = c.cohort(root/"dataset/data",proof)
    sample = Sample(root/"dataset")
    require(len(pairs)==w.SIZES[h] and len(groups)==2*len(pairs) and sample.manifest_sha256==h,"pool")
    qs = sample.by_question
    spec = c.load(root/f"config/{stage}.queue.json",proof)
    snap = verify_source(root,stage,spec)
    proof[str(root/f"provenance/{stage}/source.tar.gz")] = snap["tar_sha256"]
    require(all(j["cmd"][0]=="e002.inc_pairgrid" for j in spec["jobs"]), "mixed stage")
    old = bases(root,qs,h,proof)
    preds = defaultdict(dict)
    costs,count,signals,refs,cross = [],Counter(),{},{},{}
    pools,chosen = {},{}
    lm = tokenizer()
    for folder,part,s,files,cmd in c.jobs(root,stage,h,proof,"e002.inc_pairgrid"):
        fp,counts,rows,stream = shard(root,folder,part,s,h,files,cmd,proof)
        used = Counter(pairs=len(part),supports=len({pairs[i]["support"][s] for i in part}))
        used.update(support_tower=used["supports"]*len(MODES))
        order = [(i,role,pairs[i][role]["view_id"]) for i in part for role in c.SIDES]
        for z,(i,role,v) in zip(rows,order,strict=True):
            rid = pairs[i]["support"][s]
            require(z["key"]==[v] and z["view_id"]==v and z["support"]==s and z["role"]==role
                    and z["status"]=="passed" and z["fingerprint"]==fp and z["pair_id"]==i
                    and (s,v) not in signals,"case identity")
            if rid not in refs:
                support_cost = w.vision.validate(z["ref"])
                refs[rid] = z["ref"]
                for m in MODES:
                    costs.append(dict(support=s,mode=m,pair_id=None,role="support",view_id=rid,
                                      product=pairs[i]["product"],**support_cost[m]))
            require(refs[rid]==z["ref"],"reference changed")
            doc = z["modes"]
            signals[s,v] = controls(root,h,sample.items[v],rid,old[s,c.ARM,v+"::binary"],z,proof)
            check_sources(z,pools,chosen)
            local = w.vision.validate(z["query"])
            questions = sample.questions_of(v)
            require(all(set(d["questions"])=={q["question_id"] for q in questions} for d in doc.values()),
                    "question coverage")
            require(cross.setdefault(v,z["query"])==z["query"],"support affected visual tower")
            for m in MODES:
                costs.append(dict(support=s,mode=m,pair_id=i,role=role,view_id=v,
                                  product=pairs[i]["product"],**local[m]))
            used.update(queries=1,query_tower=len(MODES))
            for q in questions:
                key = q["question_id"]
                answers = read_out(q,s,rid,i==part[0],doc,lm,old[s,c.ARM,key],stream,fp,used)
                for m,answer in answers.items():
                    col = preds[name(s,m)]
                    require(key not in col,"duplicate")
                    col[key] = answer
        require(next(stream,None) is None and dict(used)==counts,"ledger or extra rows")
        count.update(used)
    require(len(signals)==4*len(pairs) and len(preds)==2*len(MODES) and
            all(set(qs)==z.keys() for z in preds.values()),"coverage")
    return proof,count,costs,preds,pairs,sample,signals


def save(root,stage,out):
    require(__debug__ and stage=="pairgrid01" and out==root/"summary/pairgrid" and not out.exists(),"fresh result")
    proof,counts,costs,preds,pairs,sample,signals = process(root,stage)
    manifest = sample.manifest_sha256
    result = defaultdict(list)
    result["cost"] = costs
    for s in c.SUPPORTS:
        for m in MODES:
            cs = {v:signals[s,v][m]["cells"] for v in sample.items}
            arm = name(s,m)
            main,each,products = inc_score.metrics(arm,preds[arm],pairs,sample.items,cs)
            require(main["budget"]=="16+12","row count")
            result["main"].append(main)
            result["products"].extend(products)
            if m=="a":
                ref = each
            else:
                result["flips"].extend(dict(reference=name(s,"a"),arm=arm,**z)
                                       for z in inc_score.compare(ref,each))
            for i,row in each.items():
                head = dict(support=s,mode=m,batch=pairs[i]["batch"])
                for role,t in c.SIDES.items():
                    v = pairs[i][role]["view_id"]
                    head["location_"+t] = sample.by_question.get(v+"::location",{}).get("truth_semantic")
                    for k,x in signals[s,v][m].items():
                        head[k+"_"+t] = json.dumps(x) if isinstance(x,list) else x
                result["cases"].append(dict(row,**head))
            for role in (*c.SIDES,"support"):
                group = [z for z in costs if (z["support"],z["mode"],z["role"])==(s,m,role)]
                for k,x in group[0].items():
                    if isinstance(x,(int,float)):
                        vec = np.array([z[k] for z in group])
                        result["drift"].append(dict(support=s,mode=m,role=role,metric=k,n=len(group),
                            mean=vec.mean(),minimum=vec.min(),maximum=vec.max(),nonzero=int((vec!=0).sum())))
    out.mkdir()
    for k,rows in result.items():
        table(out/(k+".csv"),rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),root=str(root),manifest=manifest,
        stage=stage,inputs=proof,counts=dict(counts),module=digest(__file__),n=len(pairs),
        modules={str(m.__file__):digest(m.__file__) for m in (w,w.vision,base,inc_score,c)},
        sha={f.name:digest(f) for f in out.glob("*.csv")},
        scope="Four attention positions per cell in all arms. Recompute selector and votes for both towers. "
              "Drift is relative to the original or to the broadcast control. Row counts exclude auditing. "
              "Assess quality separately using pairgrid-stats. No measured speed claim."))
    print(out,dict(counts),{k:len(z) for k,z in result.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--stage",default="pairgrid01")
    p.add_argument("--out",required=True,type=Path)
    save(**vars(p.parse_args()))
