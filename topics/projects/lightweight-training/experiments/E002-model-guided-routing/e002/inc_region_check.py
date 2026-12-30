"""K8 CPU acceptance. The dose values and group hashes are device attestations.

Rebuild plans without the worker matcher, compare every use of a source,
and reproduce the J8 live and K7 next-normal anchor readouts exactly.
"""
import csv
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np

from . import inc_region as w, inc_text_source_check as check
from .cohort import Sample
from .config import EXP, digest
from .inc_account import table
from .inc_camera_inputs import token
from .inc_label_inputs import MENUS, PARENTS, inputs, read, require
from .inc_relay import selected
from .runlog import write_json

PLAN = "0697dcfbe3d2c72557bb1e77ed74d4e18d07c346ca7280441e86a1c2ce0cd07a"
H2 = "961d56a520b2847360ff7f40c2eb34fb4240241bef7962262fec502a0eb5c669"


def independent(a,plan):
    """Enumerate all balanced subsets of the discordant adjacent pairs."""
    order = sorted(range(576),key=lambda j:(-a["dev"][j],j))[:24]
    require(order==a["order"] and sorted(order)==a["cells"],"H24 ranking")
    in_vote = [("lower" if c>=288 else "upper")+"-"+("left" if c%24<12 else "right")==plan["vote"]
               for c in order]
    pairs = [(i,i+1) if in_vote[i] else (i+1,i) for i in range(0,24,2) if in_vote[i]!=in_vote[i+1]]
    s = [a["dev"][c] for c in order]
    def objective(z):
        return abs(sum(s[i]-s[j] for i,j in z)),z
    n = sum(i<j for i,j in pairs)
    size = 2*min(n,len(pairs)-n)
    candidates = (tuple(sorted(z,key=lambda t:(t[0]>t[1],t[0]))) for z in combinations(pairs,size)
                  if sum(i-j for i,j in z)==0)
    best = min(candidates,key=objective)
    inside,outside = [sorted(order[t[k]] for t in best) for k in (0,1)]
    other = sorted(set(order)-set(inside+outside))
    gap = sum(s[i]-s[j] for i,j in best)/max(1,size)
    require(plan["ranks"]==[list(t) for t in best] and plan["count"]==size
            and plan["groups"]==[inside,outside,other] and plan["gap"]==gap, "incorrect rank balance")
    return order


def designs(sample,coords,plans):
    folder = sample.run.parent/"summary/typefocus"
    require(token(plans)==PLAN and digest(folder/"audit.json")==H2
            and read(folder/"audit.json")["tables"]["cases.csv"]==digest(folder/"cases.csv"), "geometry parents")
    with (folder/"cases.csv").open() as f:
        votes = {r["view_id"]:r["quadrant"] for r in csv.DictReader(f) if r["arm"]=="base"}
    design = {}
    for p in sample.pairs:
        pid = p["pair_id"]
        v = sample.items[p["visible"]["view_id"]]
        view = v["view_id"]
        plan = plans[pid]
        order = independent(coords[view+"::binary"]["choices"]["a"],plan)
        require(votes[view]==plan["vote"], "H2 quadrant changed")
        i,o,u = plan["groups"]
        cover = np.asarray(v["coverage"],float).ravel()
        require(cover.shape==(576,) and np.isfinite(cover).all() and cover.min()>=0 and cover.sum()>0,
                "mask coverage")
        prop = [float(cover[g].sum()/cover.sum()) for g in (i,o,u)]
        # How often I precedes O in actual raster order, after balancing H24 ranks.
        paired = [(order[x],order[y]) for x,y in plan["ranks"]]
        lead = sum(1 if x<y else -1 for x,y in paired)/max(1,len(i))
        design[pid] = dict(pair_id=pid,product=p["product"],camera=p["camera"],batch=p["batch"],
            code=v["defect_code"],bin=v["area_bin"],count=len(i),gap=plan["gap"],lead=lead,
            slot_gap=sum(sorted(order).index(x)-sorted(order).index(y) for x,y in paired)/max(1,len(i)),
            top=int(order[0] in i+o),vote=plan["vote"],truth=v["quadrant"],
            vote_ok=int(v["quadrant"]==plan["vote"]) if v["quadrant"] else None,
            cov_i=prop[0],cov_o=prop[1],cov_u=prop[2],groups=json.dumps(plan["groups"]),
            ranks=json.dumps(plan["ranks"]),plan=token(plan))
    for flag,expected in ((1,[211,142,32]),(0,[79,7,32])):
        subset = [r for r in design.values() if r["count"] and r["vote_ok"]==flag]
        require([len(subset),sum(r["cov_i"]>0 for r in subset),sum(r["cov_o"]>0 for r in subset)]
                ==expected,"X vote coverage")
    return design


def shard(sample,folder,proof,plans):
    root,wave = sample.run.parent,folder.parent.name
    require(folder.parents[1]==root/"work", "foreign run")
    split = folder/"pairs.json"
    batch = selected(sample,split)
    meta = folder/"provenance/region.json"
    m,fp = read(meta),digest(meta)
    model = m["model"]
    cfg = root/f"config/{wave}.queue.json"
    snap = root/f"provenance/{wave}/source.json"
    files,queue = read(snap)["files"],read(cfg)
    job, = [j for j in queue["jobs"] if j["run"]==str(folder)]
    cmd = ["e002.inc_region","--source",str(sample.run),"--pairs",str(split),"--model",model]
    latest = read(folder/"logs/latest.json")
    end = json.loads((folder/"logs/timing.jsonl").read_text().splitlines()[-1])
    path = folder/"answers/region.jsonl"
    n = 32*sum(plans[p["pair_id"]]["count"]>0 for p in batch)+6
    sha = digest(path)
    require(queue["stage"]==wave and queue["run"]==str(root) and queue["source_hash"]==digest(snap)
            and job["cmd"]==cmd==latest["argv"][-len(cmd):] and job["name"]==folder.name==latest["name"]
            and latest["passed"] and latest["code"]==0 and latest["stage"]==wave and n>6
            and job["n"]==len(batch) and job["pairs_sha256"]==m["pairs_sha"]
            and job["data_sha256"]==sample.manifest_sha256 and model in PARENTS
            and m==w.metadata(sample,split,model,proof,plans) and all(files[k]==v for k,v in m["files"].items())
            and end["event"]=="end" and end["status"]=="passed" and end["fingerprint"]==fp
            and end["notes"]==dict(expected=n,answers_sha=sha,parent=w.k7.AUDIT), "shard acceptance")
    return model,batch,path,dict(source=digest(snap),queue=digest(cfg),meta=fp,pairs_sha=digest(split),
                                model=model,rows=n,sha256=sha)


def k7anchors(sample):
    folder = sample.run.parent/"summary/text-source"
    audit = read(folder/"audit.json")
    require(digest(folder/"audit.json")=="0aa7cb5d4cac47b21c7881e81babfb35e6996000141db168a330e4280294c0f2"
            and audit["schema"]=="e002/text-source-checked-v1" and audit["source"]==str(sample.run)
            and audit["parent"]==w.k7.AUDIT and audit["rows"]==23040
            and digest(folder/"cases.csv")==audit["sha"]["cases.csv"], "K7 missing")
    records = {}
    for file,shardinfo in audit["shards"].items():
        path = Path(file)
        require(path.resolve()==path and path.parents[3]==sample.run.parent/"work"
                and digest(path)==shardinfo["sha256"], "K7 shard")
        with path.open() as stream:
            for line in stream:
                if '"arm": "000"' not in line:
                    continue
                r = json.loads(line)
                if r["role"]=="visible" and r["arm"]=="000":
                    key = r["model"],r["variant"],r["question_id"]
                    require(key not in records and r["ordinary"]==w.k7.response(r), "K7 donor")
                    records[key] = r["ordinary"],r["source"]["selection"]
    require(len(records)==1440,"K7 anchors")
    return digest(folder/"audit.json"),records


def verify_mix(source,arm,seen,selection):
    own,donor = source["own"],source["donor"]
    for src in (own,donor):
        require(len(src["groups"])==3 and all(map(check.sha,src["groups"]+[src["selected"]]))
                and seen.setdefault(src["view_id"],src)==src, "inconsistent source")
    require(all(x!=y for x,y in zip(own["groups"],donor["groups"])) and
            source["groups"]==[src["groups"][j] for j,src in enumerate(
                own if bit=="1" else donor for bit in arm)], "group mismatch")
    h = selection["row_hashes"][2]
    require(check.sha(h) and check.sha(selection["embeds_sha256"]) and
            (h==own["selected"])==(arm=="111") and (h==donor["selected"])==(arm=="000"),
            "changed source rows")
    z = np.asarray(source["dose"],float)
    require(z.shape==(3,3) and np.isfinite(z).all() and z.min()>=0 and z[:,0].max()<=math.pi+1e-5
            and (z[:,1]>0).all() and (z[:,2]<=z[:,1]+1e-4).all(), "invalid angle or distance")
    return z


def accept_pair(sample,p,plan,model,old,templates,qs,fp,records,k7,path,first):
    v = p["visible"]["view_id"]
    pid = p["pair_id"]
    code = sample.items[v]["defect_code"]
    peers = sorted((j for j in sample.pairs if (j["product"],j["camera"])==(p["product"],p["camera"])),
                   key=lambda j:j["pair_id"])
    index = peers.index(p)
    donors = dict(next=peers[(index+1)%4]["normal"]["view_id"],prev=peers[index-1]["normal"]["view_id"])
    require(len(set(donors.values())|{v,p["normal"]["view_id"]})==4, "duplicate donor")
    images,mixed,doses,embeds = {},{},{},{}
    for key in w.keys(p,first):
        line,raw = next(records)
        r = json.loads(raw)
        d,arm,m,qid = key
        q = qs[qid][m]
        role = q["role"]
        sel,s = r["selection"],r["source"]
        endpoint = arm not in w.ARMS
        vqid = v+"::type"
        prev,link = old["SS",m,vqid]
        require(r["key"]==list(key) and r["model"]==model and r["test"]=="inc-region" and
                r["direction"]==d and r["arm"]==arm and r["variant"]==m and r["support"]=="R1"
                and r["status"]=="passed" and r["fingerprint"]==fp and r["parent"]==link
                and r["input"]==prev["input"] and r["replay"]==endpoint and s["plan"]==token(plan)
                and math.isfinite(r["seconds"]) and r["seconds"]>=0 and "reused_from" not in r
                and all(r[k]==q[k] for k in w.k7.IDENTITY) and q["body"]==qs[vqid][m]["body"]
                and r["asked_id"]==q.get("asked_id",qid), "record provenance")
        for src,view in ((s["own"],q["view_id"]),(s["donor"],donors[d])):
            base = check.raster(old,view)
            require(all(src[k]==base[k] for k in ("view_id","pixels","raster"))
                    and src["raster"][0]==s["own"]["raster"][0], "wrong full raster")
        parent = prev["selection"]
        pixels = s["donor" if arm=="000" else "own"]["pixels"]
        hashes = sel["row_hashes"]
        require(sel==dict(parent,query_pixels=pixels,embeds_sha256=sel["embeds_sha256"],
                          row_hashes=[*parent["row_hashes"][:2],hashes[2],parent["row_hashes"][3]])
                and mixed.setdefault((role,d,arm),hashes[2])==hashes[2]
                and doses.setdefault((role,d),s["dose"])==s["dose"]
                and embeds.setdefault((m,hashes[2]),sel["embeds_sha256"])==sel["embeds_sha256"],
                "SS positions, source or dose changed")
        dose = verify_mix(s,arm,images,sel)
        if arm=="111":
            require(sel==parent and w.k7.response(r)==w.k7.response(prev),"J8 111 mismatch")
        if d=="next" and arm=="000":
            require((w.k7.response(r),sel)==k7[model,m,qid],"K7 000 mismatch")
        z = check.answer(r,templates,qs[qid]["base"])
        info = check.j8.semantic(z,code)
        info.pop("correct")  # No natural ground truth for a mixed record.
        yield dict(model=model,pair_id=pid,role=role[0].upper(),menu=m,direction=d,arm=arm,
                   code=code,question_id=qid,path=str(path),line=line,donor=donors[d],anchor=int(endpoint),
                   input_sha=sel["embeds_sha256"],rows_sha=hashes[2],**info,
                   **{k+"_"+g:float(dose[i,j]) for i,g in enumerate("iou")
                      for j,k in enumerate(("angle","l2","norm"))})
    require(len(images)==4 and images[v]["selected"]==parent["row_hashes"][2]
            and len(set(mixed.values()))==len(mixed)==16+3*first
            and len(set(embeds.values()))==2*len(mixed)
            and all(len({src["groups"][j] for src in images.values()})==4 for j in range(3)),
            "aliased rows or templates")


def run(source,runs,out):
    sample = Sample(source.resolve(strict=True))
    out = out.resolve()
    require(not out.exists() and out.parent==sample.run.parent/"summary", "unsafe output")
    menus,qs,coords,proof = inputs(sample)
    plans = w.design(sample,coords)
    design = designs(sample,coords,plans)
    k7_hash,anchors = k7anchors(sample)
    old = {m:w.k7.originals(sample,m,qs,proof) for m in PARENTS}
    lms = {m:check.tokenizer(m) for m in PARENTS}
    missing = {m:set(menus) for m in PARENTS}
    shards,cases = {},[]
    for folder in runs:
        model,batch,path,evidence = shard(sample,folder.resolve(strict=True),proof,plans)
        shards[str(path)] = evidence
        with path.open() as stream:
            records = enumerate(stream,1)
            first,n = True,len(cases)
            for p in batch:
                pid = p["pair_id"]
                require(pid in missing[model],"duplicate pair")
                missing[model].remove(pid)
                if not plans[pid]["count"]:
                    continue
                view = p["visible"]["view_id"]
                qid = view+"::type"
                for m in MENUS:
                    check.layout(lms[model],model,qs[qid][m],p,menus[pid],coords[view+"::binary"],
                                 old[model]["SS",m,qid][0])
                cases.extend(accept_pair(sample,p,plans[pid],model,old[model],lms[model],qs,evidence["meta"],
                                         records,anchors,path,first))
                first = False
            require(next(records,None) is None and len(cases)==n+evidence["rows"],"shard missing/extra rows")
    require(not any(missing.values()) and len(cases)==20288+6*len(shards)
            and sum(c["anchor"] for c in cases)==6*len(shards), "K8 coverage")
    out.mkdir()
    table(out/"design.csv",design.values())
    table(out/"cases.csv",cases)
    write_json(out/"audit.json",dict(schema="e002/region-checked-v1",source=str(sample.run),
        manifest=sample.manifest_sha256,selection=proof,parent=w.k7.AUDIT,plans=PLAN,h2=H2,k7=k7_hash,
        shards=shards,rows=len(cases),nonanchors=20288,anchors=6*len(shards),checker=digest(__file__),
        dependencies={k:digest(EXP/"e002"/(k+".py")) for k in ("inc_text_source_check","inc_label_grid_check",
            "inc_order_check","inc_counterpart_check","inc_account","inc_score","scoring")},
        sha={n:digest(out/n) for n in ("cases.csv","design.csv")},
        note="All responses are counterfactual. Full 1 and next 0 match J8 and K7 exactly. Previous 0 checks "
             "rows and template only. Angles, distances, norms and subset hashes are device attestations."))
    print(out,len(cases),len(shards))


if __name__=="__main__":
    run(**w.k7.j8.arguments(check=True))
