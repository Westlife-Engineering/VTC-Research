"""K6/O2 CPU acceptance. Rebuild the orders and the exact touch equivalence.

The Qwen values come from the pinned feature cache. For AD, native
permuted embeddings are attested by the worker's inverse and source checks,
not reconstructed by another vision forward. Recheck the J8 hashes, original
coordinates, permutations, positions and repeated inputs on CPU.
"""
from collections import Counter
import json
import math
import re

import torch

from . import inc_prefix_order as w, inc_label_grid_check as j8, inc_counterpart_check as j4, inc_score
from .cohort import Sample, read_lines
from .config import digest
from .inc_camera_inputs import token
from . import inc_group_check as gcheck
from .inc_label_inputs import body_hash, inputs, read, require
from .inc_parent import emit
from .inc_prefix_order import ARMS, MENUS, MODELS, k1, k3
from .inc_relay import selected
from .questions import NONE
from .runlog import tensor_digest, write_json


def shard(sample,folder,proof,designs):
    root,wave = sample.run.parent,folder.parent.name
    require(folder.parents[1]==root/"work", "foreign K6 shard")
    split = folder/"pairs.json"
    batch = selected(sample,split)
    meta = folder/"provenance/prefix-order.json"
    m,fp = read(meta),digest(meta)
    model = m["model"]
    cfg = root/f"config/{wave}.queue.json"
    snap = root/f"provenance/{wave}/source.json"
    files,queue = read(snap)["files"],read(cfg)
    job, = [j for j in queue["jobs"] if j["run"]==str(folder)]
    cmd = ["e002.inc_prefix_order","--source",str(sample.run),"--pairs",str(split),"--model",model]
    log = folder/"logs/latest.json"
    latest = read(log)
    timing = folder/"logs/timing.jsonl"
    end = read_lines(timing)[-1]
    path = folder/"answers/prefix-order.jsonl"
    sha = digest(path)
    n = 32*len(batch)
    counts = end["counts"]
    require(queue["stage"]==wave and queue["run"]==str(root) and queue["source_hash"]==digest(snap)
            and job["cmd"]==cmd==latest["argv"][-len(cmd):] and job["name"]==folder.name==latest["name"]
            and latest["passed"] and latest["code"]==0 and latest["stage"]==wave and latest["seen"]
            and job["n"]==len(batch)==counts["pairs"] and job["pairs_sha256"]==m["pairs_sha"]
            and job["data_sha256"]==sample.manifest_sha256 and model in MODELS
            and m==w.metadata(sample,split,model,proof,designs) and all(files[k]==v for k,v in m["files"].items())
            and end["event"]=="end" and end["name"]=="inc-prefix-order" and end["status"]=="passed"
            and end["fingerprint"]==fp and counts.get("records",0)+counts["previous"]==n
            and counts["paired_tower" if model=="ad" else "query_vision"]==2*len(batch)
            and (model=="ad" or counts["ref_vision"]==len(batch))
            and end["notes"]==dict(expected=n,answers_sha=sha,j8=k1.AUDIT,design=m["design"]),
            "K6 provenance or completion")
    return model,batch,path,dict(source=digest(snap),queue=digest(cfg),meta=fp,pairs_sha=digest(split),
                    model=model,rows=n,sha256=sha,first=batch[0]["pair_id"],counts=counts,
                    timing=digest(timing),latest=digest(log))


def reconstruct(order,halves):
    """Independent slot assignment by rank, including both orientations."""
    raster = sorted(order)
    require(len(set(raster))==len(raster)==24,"rank roster")
    result = {"SS":raster, "reverse":raster[::-1]}
    expected_slots = Counter((x,k) for i,x in enumerate(order) for k in (i//2,23-i//2))
    for s in ("near","hash","far"):
        slots,edges = Counter(),Counter()
        for i in "01":
            arm = s+i
            a = [None]*24
            for rank,x in enumerate(order):
                j = rank//2 if x in halves[arm] else 23-rank//2
                require(a[j] is None, "rank collision")
                a[j] = x
            require(sorted(a[:12])==halves[arm], "orientation mismatch")
            slots.update((x,k) for k,x in enumerate(a))
            edges.update((x,y) for k,x in enumerate(a) for y in a[k+1:])
            result[arm] = a
        require(slots==expected_slots and edges==Counter((x,y) for x in raster for y in raster if x!=y)
                and result[s+"0"]==result[s+"1"][::-1], "unbalanced order")
    return result


def stratum(routes,hit,other):
    """All touched identities have an equal slot or all have a mirrored slot."""
    if not hit:
        return 0
    a,b = routes["near0"], routes[other+"0"]
    if all(a.index(x)==b.index(x) for x in hit):
        return 1
    if all(a.index(x)+b.index(x)==23 for x in hit):
        return -1
    return 0


def rebuild(sample,item,rid,z,design):
    halves,sha,x = k3.design(sample,item,rid,z)
    order = sorted(range(576),key=lambda i:(-z["choices"]["a"]["dev"][i],i))[:24]
    routes = reconstruct(order,halves)
    require(design==dict(partition=sha,routes=routes), "K6 reconstructed routes")
    return dict(ref_z=x["ref_z"],query={a:tensor_digest(x["z"][v]) for a,v in routes.items()})


def selection(row,model,lm,q,ss,dd,cells,h,info,partition):
    expected,inp = j8.layout(lm,model,q,"SS",cells)
    sel = row["selection"]
    rr = sel["row_hashes"]
    full = dd["selection"]["row_hashes"][::2]
    require(row["input"]==inp and row["partition"]==partition and row["full_z"]==full
            and len(rr)==4 and all(re.fullmatch("[0-9a-f]{64}",x) for x in [*rr,sel["embeds_sha256"]])
            and all(ss[k]==v for k,v in info.items()) and rr[:2]==ss["row_hashes"][:2]
            and rr[1::2]==[tensor_digest(torch.tensor(t)) for t in (expected["ref_anchors"],cells)]
            and all(ss[k]==expected[k] for k in ("ref_anchors","template_sha256","endpoint")),
            "K6 source, layout or slots")
    expected.update(info,row_hashes=rr,embeds_sha256=sel["embeds_sha256"])
    require(sel==expected and (model=="ad" or (full[0]==h["ref_z"] and rr[2]==h["query"][row["arm"]]))
            and (row["arm"]!="SS" or sel==ss), "K6 values, labels or positions")


def verify(row,key,model,questions,lm,old,seen,info,design,h,fp,replay):
    arm,menu,qid = key
    q = questions[menu]
    require(row["key"]==list(key) and row["status"]=="passed" and row["fingerprint"]==fp
            and row["test"]=="inc-prefix-order" and row["model"]==model and row["support"]=="R1"
            and row["arm"]==arm and row["variant"]==menu and row["asked_id"]==q.get("asked_id",qid)
            and row["body_sha256"]==body_hash(q) and math.isfinite(row["seconds"]) and row["seconds"]>=0
            and all(row[k]==q[k] for k in k1.IDENTITY), "K6 identity, order or menu")
    ss = old["SS",menu,qid][0]["selection"]
    cells = design["routes"][arm]
    selection(row,model,lm,q,ss,old["DD","base",qid][0],cells,h,info,design["partition"])
    if arm=="SS":
        prev,link = k3.full_replay(old[key])
    else:
        prev,link = seen.get(tuple(cells)),None
        require(prev is None or row["selection"]==prev["selection"],"alias of different packed input")
    kind = gcheck.ancestry(row,prev,link,replay)
    if kind=="short":  # K3 names any non-replayed external parent "short".
        require(arm=="SS" and link["key"]==list(key), "foreign external input")
        kind = "parent"
    return j4.answer(row,lm,questions["base"]),kind


def run(source,runs,out):
    sample = Sample(source.resolve(strict=True))
    out = out.resolve()
    root = sample.run.parent
    require(not out.exists() and out.parent==root/"summary","unsafe output")
    donors,qs,coords,proof = inputs(sample)
    designs = w.assignments(sample,coords,proof)
    folder = root/"summary/prefix-order-design"
    strata = read_lines(folder/"strata.jsonl")
    require(digest(folder/"strata.jsonl")==read(folder/"audit.json")["strata"]
            and strata==w.slices(sample,designs), "changed touch strata")
    strata = {s["pair_id"]:s for s in strata}
    old = {m:k1.parents(sample,m,qs,proof) for m in MODELS}
    lms = {m:j4.tokenizer(m) for m in MODELS}
    missing = {m:set(donors) for m in MODELS}
    counts = {m:Counter() for m in MODELS}
    shards,rows,refs,cache = {},[],{},{}
    for shard_dir in runs:
        model,batch,path,evidence = shard(sample,shard_dir.resolve(strict=True),proof,designs)
        shards[str(path)] = evidence
        measured = Counter()
        with path.open() as f:
            line = 0
            for i,p in enumerate(batch):
                pid,rid = p["pair_id"],p["support"]["R1"]
                require(pid in missing[model],"duplicate K6 pair")
                missing[model].remove(pid)
                v = sample.items[p["visible"]["view_id"]]
                code = v["defect_code"]
                cov = torch.tensor(v["coverage"],dtype=torch.float64).flatten()
                t = strata[pid]
                donor = donors[pid]
                src, = [z for z in sample.by_pair[donor] if z["kind"]=="type" and z["role"]=="normal"]
                order = list(src["menu"].values())
                for side,item in sample.sides(p):
                    view = item["view_id"]
                    qid = view+"::type"
                    z = coords[view+"::binary"]
                    d = designs[view]
                    if view not in cache:
                        cache[view] = rebuild(sample,item,rid,z,d)
                    h = cache[view]
                    dd = old[model]["DD","base",qid][0]["selection"]
                    require(z["choices"]["a"]["donor"]==rid and dd["query_pixels"]==z["query_pixels"]
                            and (model=="ad" or dd["row_hashes"][::2]==[h["ref_z"],z["query_z"]]),
                            "support or full J8 query")
                    info = dict(support_view_id=rid,support="R1",ref_pixels=dd["ref_pixels"],
                                query_pixels=z["query_pixels"],selector_sha=token(z),
                                menu_pair_id=donor,comparison="off" if model=="ad" else "absent")
                    require(refs.setdefault(rid,info["ref_pixels"])==info["ref_pixels"],"support pixels")
                    if side=="visible":
                        hit = {x for x in d["routes"]["SS"] if cov[x]>0}
                        require(t["view_id"]==view and t["n_hit"]==len(hit) and all(
                            t[s]==stratum(d["routes"],hit,s) for s in ("hash","far")), "touch matching")
                    embeds,hashes = {},{}
                    for m in MENUS:
                        q = qs[qid][m]
                        require(list(q["menu"].values())==(order if m=="base" else order[1:]+order[:1])
                                and q["menu"][q["truth_letter"]]==q["truth_semantic"]==(code if side=="visible" else NONE)
                                and old[model]["SS",m,qid][0]["selection"]["query_cells"]==d["routes"]["SS"],
                                "common menu, truth or H24 cells")
                        seen = {}
                        for arm in ARMS:
                            line += 1
                            r = json.loads(next(f))
                            ans,kind = verify(r,(arm,m,qid),model,qs[qid],lms[model],old[model],seen,info,d,h,
                                              evidence["meta"],arm=="SS" and i==0)
                            counts[model][kind] += 1
                            reuse = kind in ("alias","parent")
                            if line>evidence["counts"]["previous"]:
                                measured.update(records=1,reused=int(reuse),generations=int(not reuse),
                                    replays=int(kind=="replays"),generated_tokens=0 if reuse else r["answer"]["steps"])
                            s = r["selection"]
                            cells = tuple(s["query_cells"])
                            seen.setdefault(cells,r)
                            require(hashes.setdefault(cells,s["row_hashes"])==s["row_hashes"]
                                    and embeds.setdefault(s["embeds_sha256"],(m,cells))==(m,cells),
                                    "inconsistent values or unexpected duplicate embeddings")
                            rows.append(dict(arm=arm,model=model,menu=m,role=side[0].upper(),product=p["product"],
                                camera=p["camera"],pair_id=pid,batch=p["batch"],code=code,bin=v["area_bin"],
                                question_id=qid,menu_pair_id=donor,truth=q["truth_semantic"],truth_letter=q["truth_letter"],
                                path=str(path),line=line,replay=int(r["replay"]),reused=int(reuse),origin=kind,
                                hit=t["n_hit"],match_far=t["far"],match_hash=t["hash"],**j8.semantic(ans,code)))
            require(not f.read().strip() and line==evidence["rows"]
                    and all(measured[k]==evidence["counts"].get(k,0) for k in
                            ("records","reused","generations","replays","generated_tokens")), "shard size or ledger")
    require(not any(missing.values()) and len(rows)==23040 and len(cache)==720 and len(set(refs.values()))==90,
            "incomplete K6")
    for model,c in counts.items():
        require(c["new"]==9968 and c["alias"]==112 and c["replays"]+c["parent"]==1440
                and c["replays"]==4*sum(s["model"]==model for s in shards.values()),"K6 reuse or replays")
    out.mkdir(exist_ok=False)
    emit(out/"cases.csv",rows)
    write_json(out/"audit.json",dict(schema="e002/prefix-order-checked-v1",source=str(sample.run),
        manifest=sample.manifest_sha256,selection=proof,j8=k1.AUDIT,design=token(designs),shards=shards,
        arms=list(ARMS),menus=list(MENUS),rows=len(rows),counts=counts,checker=digest(__file__),
        scorer=digest(inc_score.__file__),decode_check=digest(j4.__file__),layout_check=digest(j8.__file__),
        lineage_check=digest(gcheck.__file__),sha={"cases.csv":digest(out/"cases.csv")},
        note="SS includes J8 reuses and mandatory replays. AD permuted values are GPU attestations. "
             "hit and match columns always describe the paired V. Zero hit is separate."))
    print(out,len(rows),counts)


if __name__=="__main__":
    run(**w.j8.arguments(check=True))
