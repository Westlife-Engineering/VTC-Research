"""CPU acceptance for K3. Recompute the 720 route sets from the pinned J7 caches.

Check Qwen query values from the tensor cache and both native full merger
hashes against J8 DD. AD subset values and packed embeddings are GPU
attestations. Check consistency on repeated routes and across menus.
"""
from collections import Counter
import json
import math
import re

import numpy as np
import torch

from . import inc_group as worker, inc_label_grid_check as j8, inc_counterpart_check as j4, inc_score
from .cohort import Sample
from .config import digest
from .inc_camera_inputs import token
from .inc_group import ARMS, MENUS, MODELS, k1
from .inc_label_inputs import body_hash, inputs, read, require
from .inc_parent import emit
from .inc_relay import selected
from .questions import NONE
from .runlog import tensor_digest, write_json


def shard(sample,folder,proof):
    root,wave = sample.run.parent,folder.parent.name
    require(folder.parents[1]==root/"work","foreign K3 shard")
    split = folder/"pairs.json"
    batch = selected(sample,split)
    meta = folder/"provenance/group.json"
    m,fp = read(meta),digest(meta)
    model = m["model"]
    cfg = root/f"config/{wave}.queue.json"
    snap = root/f"provenance/{wave}/source.json"
    files,queue = read(snap)["files"],read(cfg)
    job, = [j for j in queue["jobs"] if j["run"]==str(folder)]
    cmd = ["e002.inc_group","--source",str(sample.run),"--pairs",str(split),"--model",model]
    latest = read(folder/"logs/latest.json")
    end = json.loads((folder/"logs/timing.jsonl").read_text().splitlines()[-1])
    path = folder/"answers/group.jsonl"
    sha = digest(path)
    n = 32*len(batch)+4
    counts = end["counts"]
    require(queue["stage"]==wave and queue["run"]==str(root) and queue["source_hash"]==digest(snap)
            and job["cmd"]==cmd==latest["argv"][-len(cmd):] and job["name"]==folder.name==latest["name"]
            and latest["passed"] and latest["code"]==0 and latest["stage"]==wave and latest["seen"]
            and job["n"]==len(batch)==counts["pairs"] and job["pairs_sha256"]==m["pairs_sha"]
            and job["data_sha256"]==sample.manifest_sha256 and model in MODELS
            and m==worker.metadata(sample,split,model,proof) and all(files[k]==v for k,v in m["files"].items())
            and end["event"]=="end" and end["name"]=="inc-group" and end["status"]=="passed"
            and end["fingerprint"]==fp and counts.get("records",0)+counts["previous"]==n
            and counts["paired_tower" if model=="ad" else "query_vision"]==2*len(batch)
            and (model=="ad" or counts["ref_vision"]==len(batch))
            and end["notes"]==dict(expected=n,answers_sha=sha,j8=k1.AUDIT),"K3 provenance or completion")
    return model,batch,path,dict(source=digest(snap),queue=digest(cfg),meta=fp,pairs_sha=digest(split),
                                 model=model,rows=n,sha256=sha,first=batch[0]["pair_id"],counts=counts)


def rebuild(sample,item,rid,data):
    routes,sha,x = worker.design(sample,item,rid,data)
    # Independent rank/tie check and one member per consecutive rank pair.
    order = sorted(range(576),key=lambda i:(-data["choices"]["a"]["dev"][i],i))[:24]
    for name in ("near","far","hash"):
        for i in range(2):
            kept = set(routes[name+str(i)])
            require(all((a in kept)!=(b in kept) for a,b in zip(order[::2],order[1::2])),"rank imbalance")
    return dict(routes=routes,token=sha,ref_z=x["ref_z"],
                query={arm:tensor_digest(x["z"][cells]) for arm,cells in routes.items()})


def selection(row,model,lm,q,key,baseline,dd,design,info):
    arm,menu,qid = key
    s = row["selection"]
    ss = baseline["selection"]
    cells = design["routes"][arm] if arm!="SS" else ss["query_cells"]
    expected,inp = j8.layout(lm,model,q,"SS",cells)
    expected.update(info)
    require(row["input"]==inp and all(ss[k]==info[k] for k in info)
            and all(ss[k]==expected[k] for k in ("template_sha256","ref_anchors","endpoint")),
            "template, support or dimensions")
    if arm=="SS":
        require(s==ss and all(s[k]==v for k,v in expected.items()),"changed J8 replay selection")
        return
    full = dd["selection"]["row_hashes"][::2]
    rows = s["row_hashes"]
    require(len(rows)==4 and all(re.fullmatch("[0-9a-f]{64}",x) for x in [*rows,s["embeds_sha256"]])
            and rows[:2]==ss["row_hashes"][:2] and rows[1::2]==[tensor_digest(torch.tensor(t))
            for t in (expected["ref_anchors"],cells)],"K3 row hashes")
    expected.update(row_hashes=rows,embeds_sha256=s["embeds_sha256"],full_z=full,partition_sha=design["token"])
    require(s==expected and (model=="ad" or (full[0]==design["ref_z"] and rows[2]==design["query"][arm])),
            "K3 physical inputs or positions")


def ancestry(row,prev,link,replay):
    require(row["parent"]==link and row["replay"] is replay,"K3 lineage or replay policy")
    if prev is not None:
        require(all(row[k]==prev[k] for k in (*worker.OUTPUT,*k1.IDENTITY,"body_sha256","asked_id","variant",
                                               "support")),"changed answer or target")
    if prev is not None and not replay:
        require(row["reused_from"]==prev["key"] and row["seconds"]==0,"wrong reuse key")
        return "short" if link else "alias"
    require("reused_from" not in row,"unexpected reuse")
    return "replays" if replay else "new"


def verify(row,key,model,questions,lm,old,short,seen,info,design,data,fp):
    arm,menu,qid = key
    q = questions[menu]
    require(row["key"]==list(key) and row["status"]=="passed" and row["fingerprint"]==fp
            and row["test"]=="inc-group" and row["model"]==model and row["support"]=="R1"
            and row["arm"]==arm and row["variant"]==menu and row["asked_id"]==q.get("asked_id",qid)
            and row["body_sha256"]==body_hash(q) and math.isfinite(row["seconds"]) and row["seconds"]>=0
            and all(row[k]==q[k] for k in k1.IDENTITY),"K3 row identity/order or menu")
    baseline = old["SS",menu,qid]
    dd = old["DD","base",qid][0]
    selection(row,model,lm,q,key,baseline[0],dd,design,info)
    if arm=="SS":
        prev,link = worker.full_replay(baseline)
    else:
        prev,link = worker.prior(arm,menu,q,row["selection"],data["choices"]["a"]["cache"],short,seen)
    kind = ancestry(row,prev,link,arm=="SS")
    z = j4.answer(row,lm,questions["base"])
    return z,kind


def run(source,runs,out):
    sample = Sample(source.resolve(strict=True))
    out = out.resolve()
    require(not out.exists() and out.parent==sample.run.parent/"summary","unsafe output")
    donors,qs,coords,proof = inputs(sample)
    old = {m:k1.parents(sample,m,qs,proof) for m in MODELS}
    short = worker.short_parents(sample)
    lms = {m:j4.tokenizer(m) for m in MODELS}
    missing = {m:set(donors) for m in MODELS}
    counts = {m:Counter() for m in MODELS}
    shards,rows,refs,designs = {},[],{},{}
    for folder in runs:
        model,batch,path,evidence = shard(sample,folder.resolve(strict=True),proof)
        shards[str(path)] = evidence
        measured = Counter()
        with path.open() as f:
            line = 0
            for i,p in enumerate(batch):
                pid,rid = p["pair_id"],p["support"]["R1"]
                require(pid in missing[model],"duplicate K3 pair")
                missing[model].remove(pid)
                v = sample.items[p["visible"]["view_id"]]
                code = v["defect_code"]
                cov = np.asarray(v["coverage"],float).ravel()
                require(cov.shape==(576,) and np.isfinite(cov).all() and cov.min()>=0 and cov.sum()>0,"coverage")
                donor = donors[pid]
                src, = [t for t in sample.by_pair[donor] if t["kind"]=="type" and t["role"]=="normal"]
                order = list(src["menu"].values())
                for side,item in sample.sides(p):
                    view = item["view_id"]
                    qid = view+"::type"
                    data = coords[view+"::binary"]
                    a = data["choices"]["a"]
                    if view not in designs:
                        designs[view] = rebuild(sample,item,rid,data)
                    design = designs[view]
                    dd = old[model]["DD","base",qid][0]["selection"]
                    require(a["donor"]==rid and dd["query_pixels"]==data["query_pixels"]
                            and (model=="ad" or dd["row_hashes"][::2]==[design["ref_z"],data["query_z"]]),
                            "support or full J8 query")
                    info = dict(support_view_id=rid,support="R1",ref_pixels=dd["ref_pixels"],
                                query_pixels=data["query_pixels"],selector_sha=token(data),
                                menu_pair_id=donor,comparison="off" if model=="ad" else "absent")
                    require(refs.setdefault(rid,info["ref_pixels"])==info["ref_pixels"],"changed support pixels")
                    embeds,hashes = {},{}
                    for m,q in qs[qid].items():
                        require(list(q["menu"].values())==(order if m=="base" else order[1:]+order[:1])
                                and q["menu"][q["truth_letter"]]==q["truth_semantic"]==(code if side=="visible" else NONE)
                                and old[model]["SS",m,qid][0]["selection"]["query_cells"]==a["cells"],
                                "common menu, truth or H24 cells")
                        seen = {}
                        for arm in (("SS",*ARMS) if i==0 else ARMS):
                            line += 1
                            r = json.loads(next(f))
                            z,kind = verify(r,(arm,m,qid),model,qs[qid],lms[model],old[model],
                                            short if model=="qwen" else {},seen,info,design,data,evidence["meta"])
                            counts[model][kind] += 1
                            reused = kind in ("alias","short")
                            if line>evidence["counts"]["previous"]:
                                measured.update(records=1,reused=int(reused),generations=int(not reused),
                                                replays=int(kind=="replays"),
                                                generated_tokens=0 if reused else r["answer"]["steps"])
                            s = r["selection"]
                            cells = tuple(s["query_cells"])
                            seen.setdefault(cells,r)
                            require(hashes.setdefault(cells,s["row_hashes"])==s["row_hashes"]
                                    and embeds.setdefault(s["embeds_sha256"],(m,cells))==(m,cells),
                                    "inconsistent rows or duplicate packed input")
                            if arm=="SS":
                                continue
                            rows.append(dict(arm=arm,model=model,menu=m,role=side[0].upper(),product=p["product"],
                                camera=p["camera"],pair_id=pid,batch=p["batch"],code=code,bin=v["area_bin"],
                                question_id=qid,menu_pair_id=donor,truth=q["truth_semantic"],truth_letter=q["truth_letter"],
                                coverage=float(cov[list(cells)].sum()/cov.sum()) if side=="visible" else None,
                                path=str(path),line=line,replay=0,reused=int(reused),**j8.semantic(z,code)))
            require(not f.read().strip() and line==evidence["rows"]
                    and all(measured[k]==evidence["counts"].get(k,0) for k in
                            ("records","reused","generations","replays","generated_tokens")),"shard size or ledger")
    require(not any(missing.values()) and len(rows)==23040 and len(designs)==720 and len(set(refs.values()))==90
            and counts["qwen"]["short"]==180 and counts["ad"]["short"]==0
            and counts["ad"]["alias"]==counts["qwen"]["alias"]==112,"incomplete K3 or reuse totals")
    out.mkdir(exist_ok=False)
    emit(out/"cases.csv",rows)
    with (out/"routes.jsonl").open("w") as f:
        for view in sorted(designs):
            f.write(json.dumps(dict(view_id=view,token=designs[view]["token"]),sort_keys=True)+"\n")
    write_json(out/"audit.json",dict(schema="e002/group-checked-v1",source=str(sample.run),
        manifest=sample.manifest_sha256,selection=proof,j8=k1.AUDIT,short=worker.SHORT,shards=shards,
        arms=list(ARMS),menus=list(MENUS),rows=len(rows),counts=counts,checker=digest(__file__),
        scorer=digest(inc_score.__file__),decode_check=digest(j4.__file__),layout_check=digest(j8.__file__),
        sha={name:digest(out/name) for name in ("cases.csv","routes.jsonl")},
        note="SS replays excluded. N rank1 uses the paired V code. AD subset values are GPU attestations."))
    print(out,len(rows),counts)


if __name__=="__main__":
    run(**worker.j8.arguments(check=True))
