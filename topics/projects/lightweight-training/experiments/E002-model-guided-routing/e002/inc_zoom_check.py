"""Z1 CPU acceptance. Rebuild the three packed inputs independently.

Replay reduction and BF16 routing from the pinned J7 cache and retained
four-row groups. The vision forwards and packed embedding hashes are GPU
attestations. No GPU or model weights are required for this audit.
"""
from collections import Counter
import json
import math
import re

import numpy as np
import torch

from . import inc_zoom as worker, inc_label_grid_check as j8
from .cohort import Sample, view_key
from .config import digest
from .images import load
from .inc_camera_inputs import token
from .inc_counterpart_check import answer, tokenizer
from .inc_label_inputs import MENUS, inputs, read, require
from .inc_parent import emit
from .inc_relay import selected
from .inc_zoom import ARMS, ZOOMS
from .questions import NONE
from .runlog import tensor_digest, write_json


def shard(sample,folder,proof):
    root,wave = sample.run.parent,folder.parent.name
    require(folder.parents[1]==root/"work","foreign zoom shard")
    split = folder/"pairs.json"
    batch = selected(sample,split)
    meta = folder/"provenance/zoom.json"
    m,fp = read(meta),digest(meta)
    cfg = root/f"config/{wave}.queue.json"
    snap = root/f"provenance/{wave}/source.json"
    files,queue = read(snap)["files"],read(cfg)
    job, = [j for j in queue["jobs"] if j["run"]==str(folder)]
    cmd = ["e002.inc_zoom","--source",str(sample.run),"--pairs",str(split)]
    latest = read(folder/"logs/latest.json")
    end = json.loads((folder/"logs/timing.jsonl").read_text().splitlines()[-1])
    path = folder/"answers/zoom.jsonl"
    sha = digest(path)
    n = 20*len(batch)
    counts = end["counts"]
    require(queue["stage"]==wave and queue["run"]==str(root) and queue["source_hash"]==digest(snap)
            and job["cmd"]==cmd==latest["argv"][-len(cmd):] and job["name"]==folder.name==latest["name"]
            and latest["passed"] and latest["code"]==0 and latest["stage"]==wave and latest["seen"]
            and job["n"]==len(batch)==counts["pairs"] and job["pairs_sha256"]==m["pairs_sha"]
            and job["data_sha256"]==sample.manifest_sha256 and m==worker.metadata(sample,split,proof)
            and all(files[k]==v for k,v in m["files"].items())
            and end["event"]=="end" and end["name"]=="inc-zoom" and end["status"]=="passed"
            and end["fingerprint"]==fp and counts.get("records",0)+counts["previous"]==n
            and counts["ref_vision"]==len(batch) and counts["query_vision"]==2*len(batch)
            and counts["zoom_vision"]==6*len(batch)
            and end["notes"]==dict(expected=n,answers_sha=sha,j8=worker.h3.AUDIT),"Z1 provenance or completion")
    return batch,path,dict(source=digest(snap),queue=digest(cfg),meta=fp,pairs_sha=digest(split),
                           rows=n,sha256=sha,first=batch[0]["pair_id"],counts=counts)


def packed_hashes(px,top,left):
    """Crop in merger order. Each source patch becomes one new merger.

    Pixel uses four 7x7 quadrants expanded to 14x14, patch copies the
    entire patch four times, tile repeats the original 12x12 mergers.
    This uses both temporal planes directly, without unpack/pack.
    """
    crop = px.reshape(24,24,2,2,1176)[top:top+12,left:left+12]
    patches = crop.permute(0,2,1,3,4).reshape(576,1176)
    small = patches.reshape(576,3,2,2,7,2,7).permute(0,3,5,1,2,4,6)
    return dict(pixel=tensor_digest(small.repeat_interleave(2,-1).repeat_interleave(2,-2)),
                patch=tensor_digest(patches.repeat_interleave(4,0)),
                tile=tensor_digest(crop.repeat(2,2,1,1,1)))


def check_groups(win,arm,groups):
    """Assign each transformed merger to its source by inverse coordinates."""
    parent = {}
    for k in range(576):
        y,x = divmod(k,24)
        dy,dx = (y%12,x%12) if arm=="tile" else (y//2,x//2)
        parent.setdefault((win["top"]+dy)*24+win["left"]+dx,[]).append(k)
    require(len(parent)==144 and all(len(g)==4 for g in parent.values())
            and win["inside"]==sorted(parent.keys() & set(win["cells"]))
            and groups==[parent[c] for c in win["inside"]],"wrong spatial grouping")


def original(sample,item,rid,data):
    view = item["view_id"]
    a = data["choices"]["a"]
    cache = sample.run.parent/"cache/features/qwen"/(view_key(view)+".pt")
    require(cache.resolve()==cache and digest(cache)==a["cache"],"changed J7 cache")
    x = torch.load(cache,map_location="cpu",weights_only=True)
    z = x["z"]
    require(x["view_id"]==view and x["support"]=="R1" and x["support_view_id"]==a["donor"]==rid
            and x["manifest"]==sample.manifest_sha256 and x["image"]==item["image_sha256"]
            and x["pixels_sha256"]==data["query_pixels"] and data["qid"]==view+"::binary"
            and z.shape==(576,3584) and z.dtype==torch.bfloat16 and tensor_digest(z)==data["query_z"]
            and x["dev"][list(x["taps"]).index(24)].tolist()==a["dev"]
            and tensor_digest(z[a["cells"]])==a["selected_z"],"J7 support, query or H24 changed")
    return z[a["cells"]]


def validate_dose(win,routes,dose):
    inside,indices = win["inside"],win["indices"]
    n = len(inside)
    orig = routes["SS"]
    for arm in ARMS:
        changes = (routes[arm]!=orig).sum(1)
        require(len(dose[arm])==n and int(changes.sum())==int(changes[indices].sum()),"off-window change")
        for i,entry in enumerate(dose[arm]):
            require(entry["cell"]==inside[i] and entry["changed_values"]==int(changes[indices[i]])
                    and entry["changed"]==int(changes[indices[i]]>0)
                    and 0<=entry["norm_error"]<=0.004 and 0<=entry["angle_error"]<=0.004
                    and 0<=entry["angle"]<=math.pi,"invalid BF16 dose or excessive rounding")
            if arm=="roll":
                require(entry["donor"]==inside[(i+1)%n] and 0<=entry["projection_norm"]<=1+1e-12
                        and entry["target_angle"]==dose["pixel"][i]["angle"]
                        and (entry["failed"] or n>1 and entry["projection_norm"]>worker.EPS),
                        "wrong cyclic donor or angle target")
                if entry["failed"]:
                    j = indices[i]
                    require(torch.equal(routes["roll"][j],routes["pixel"][j]),"failed roll must reuse pixel")
            else:
                require(entry["donor"]==inside[i] and not entry["failed"],"unexpected donor or failure")


def features(sample,folder,fp,item,rid,data):
    qid = item["view_id"]+"::type"
    path = folder/"evidence"/(view_key(qid)+".pt")
    require(path.resolve(strict=True)==path,"redirected evidence")
    link = dict(path=str(path),sha256=digest(path))
    rec = torch.load(path,map_location="cpu",weights_only=True)
    info,raw = rec["info"],rec["raw"]
    win = worker.window(data["choices"]["a"])
    top,left,peak = [win[k] for k in ("top","left","peak")]
    require(info["fingerprint"]==fp and info["question_id"]==qid and info["window"]==win
            and win["inside"] and peak in win["inside"] and set(info["trace"])==set(ZOOMS),
            "wrong evidence or empty window")
    px,thw = load(sample.data/item["image"])
    require(tensor_digest(px)==data["query_pixels"] and thw.tolist()==[[1,48,48]],"original pixels")
    hashes = packed_hashes(px,top,left)
    for arm in ZOOMS:
        trace = info["trace"][arm]
        check_groups(win,arm,trace["groups"])
        require(trace["pixels"]==hashes[arm] and trace["shape"]==[576,3584]
                and trace["pixel_shape"]==[2304,1176] and re.fullmatch("[a-f0-9]{64}",trace["z"])
                and trace["rows"]==tensor_digest(raw[arm]),"changed transformed pixels or merger groups")
    ss = original(sample,item,rid,data)
    routes,dose = worker.rebuild(ss,win,raw)
    routed = {k:tensor_digest(t) for k,t in routes.items()}
    require(dose==info["dose"] and routed==info["routed"],"changed dose or query rows")
    validate_dose(win,routes,dose)
    feature_rows,dose_rows = [],[]
    for arm in ARMS:
        d = dose[arm]
        t = info["trace"].get("pixel" if arm=="roll" else arm,{})
        feature_rows.append(dict(question_id=qid,arm=arm,top=top,left=left,peak=peak,n_window=len(d),
            singleton=int(len(d)==1),changed_rows=sum(v["changed"] for v in d),
            changed_values=sum(v["changed_values"] for v in d),failed=sum(v["failed"] for v in d),
            max_norm_error=max(v["norm_error"] for v in d),max_angle_error=max(v["angle_error"] for v in d),
            input_shape="2304x1176",merger_shape="576x3584",query_shape="24x3584",support_shape="64x3584",
            original_pixels=data["query_pixels"],original_z=data["query_z"],
            pixels=t.get("pixels",data["query_pixels"]),z=t.get("z",data["query_z"]),
            groups_sha=t.get("rows"),routed_sha=routed[arm],**link))
        dose_rows.extend(dict(question_id=qid,arm=arm,**v) for v in d)
    return link,routed,feature_rows,dose_rows


def verify(row,key,fp,prev,link,evidence,first,routed,seen,base,lm):
    arm,m,qid = key
    replay = arm=="SS" and first
    alias = seen.get(routed)
    reuse = prev if arm=="SS" and not replay else alias
    sel = row["selection"]
    s = prev["selection"]
    hashes = list(s["row_hashes"])
    hashes[2] = routed
    require(row["key"]==list(key) and row["arm"]==arm and row["variant"]==m and row["question_id"]==qid
            and row["status"]=="passed" and row["test"]=="inc-zoom" and row["fingerprint"]==fp
            and row["evidence"]==evidence and row["replay"] is replay and row["parent"]==link
            and math.isfinite(row["seconds"]) and row["seconds"]>=0
            and all(row[k]==prev[k] for k in ("body_sha256","asked_id","input","model","support",
                "kind","defect_code","small_batch","role","pair_id","view_id","product","camera","area_bin",
                "truth_semantic","truth_letter")),"Z1 lineage, question or input")
    require(sel==dict(s,row_hashes=hashes,embeds_sha256=sel["embeds_sha256"])
            and re.fullmatch("[0-9a-f]{64}",sel["embeds_sha256"]),"non-query changes")
    expected = prev if arm=="SS" else alias
    if expected is not None:
        require(sel==expected["selection"] and all(row[k]==expected[k] for k in worker.OUTPUT),
                "reused or replayed answer changed")
    if reuse is not None:
        require(row["reused_from"]==reuse["key"] and row["seconds"]==0,"bad reuse")
    else:
        require("reused_from" not in row,"unexpected reuse")
    kind = "replays" if replay else "reused" if arm=="SS" else "alias" if alias else "new"
    return answer(row,lm,base),kind


def run(source,runs,out):
    sample = Sample(source.resolve(strict=True))
    out = out.resolve()
    require(not out.exists() and out.parent==sample.run.parent/"summary","unsafe output")
    donors,qs,coords,proof = inputs(sample)
    old = worker.h3.originals(sample,qs,proof)
    lm = tokenizer("qwen")
    missing = set(donors)
    counts = Counter()
    shards,cases,summary,doses = {},[],[],[]
    for folder in runs:
        folder = folder.resolve(strict=True)
        batch,path,evidence = shard(sample,folder,proof)
        shards[str(path)] = evidence
        measured = Counter()
        with path.open() as f:
            line = 0
            for i,p in enumerate(batch):
                pid,rid = p["pair_id"],p["support"]["R1"]
                require(pid in missing,"duplicate Z1 pair")
                missing.remove(pid)
                donor = donors[pid]
                src, = [t for t in sample.by_pair[donor] if t["kind"]=="type" and t["role"]=="normal"]
                order = list(src["menu"].values())
                v = sample.items[p["visible"]["view_id"]]
                code = v["defect_code"]
                cov = np.asarray(v["coverage"],float).ravel()
                require(cov.shape==(576,) and np.isfinite(cov).all() and cov.min()>=0 and cov.sum()>0,"coverage")
                for side,item in sample.sides(p):
                    qid = item["view_id"]+"::type"
                    data = coords[item["view_id"]+"::binary"]
                    ev,routed,feature_rows,dose_rows = features(sample,folder,evidence["meta"],item,rid,data)
                    summary.extend(feature_rows)
                    doses.extend(dose_rows)
                    cells = data["choices"]["a"]["cells"]
                    embeds = {}
                    for m,q in qs[qid].items():
                        prev,link = old[m,qid]
                        expected,inp = j8.layout(lm,"qwen",q,"SS",cells)
                        expected.update(menu_pair_id=donor,support="R1",support_view_id=rid,selector_sha=token(data),
                                        query_pixels=data["query_pixels"],comparison="absent")
                        require(list(q["menu"].values())==(order if m=="base" else order[1:]+order[:1])
                                and q["menu"][q["truth_letter"]]==q["truth_semantic"]==(code if side=="visible" else NONE)
                                and prev["input"]==inp and all(prev["selection"][k]==v for k,v in expected.items()),
                                "J8 menu, support or positions")
                        seen = {}
                        for arm in ARMS:
                            line += 1
                            row = json.loads(next(f))
                            z,kind = verify(row,(arm,m,qid),evidence["meta"],prev,link,ev,i==0,routed[arm],
                                            seen,qs[qid]["base"],lm)
                            s = row["selection"]
                            seen.setdefault(routed[arm],row)
                            require(embeds.setdefault(s["embeds_sha256"],(m,routed[arm]))==(m,routed[arm]),
                                    "same embedding for different input")
                            counts[kind] += 1
                            reused = kind in ("alias","reused")
                            if line>evidence["counts"]["previous"]:
                                measured.update(records=1,reused=int(reused),generations=int(not reused),
                                                replays=int(kind=="replays"),
                                                generated_tokens=0 if reused else row["answer"]["steps"])
                            cases.append(dict(arm=arm,model="qwen",menu=m,role=side[0].upper(),product=p["product"],
                                camera=p["camera"],pair_id=pid,batch=p["batch"],code=code,bin=v["area_bin"],
                                question_id=qid,menu_pair_id=donor,truth=q["truth_semantic"],truth_letter=q["truth_letter"],
                                coverage=float(cov[cells].sum()/cov.sum()) if side=="visible" else None,
                                path=str(path),line=line,replay=int(row["replay"]),reused=int(reused),**j8.semantic(z,code)))
            require(not f.read().strip() and line==evidence["rows"]
                    and all(measured[k]==evidence["counts"].get(k,0) for k in
                            ("records","reused","generations","replays","generated_tokens")),"shard size or ledger")
    require(not missing and len(cases)==7200 and counts["replays"]==4*len(shards)
            and counts["reused"]==1440-4*len(shards) and counts["new"]+counts["alias"]==5760
            and len(summary)==3600 and len(doses)==sum(r["n_window"] for r in summary)
            and {r["arm"] for r in summary if r["changed_rows"]}==set(ARMS[1:]),"incomplete or inert Z1")
    out.mkdir(exist_ok=False)
    hashes = {}
    for name,rows in (("cases.csv",cases),("features.csv",summary),("dose.csv",doses)):
        emit(out/name,rows)
        hashes[name] = digest(out/name)
    write_json(out/"audit.json",dict(schema="e002/zoom-checked-v1",source=str(sample.run),
        manifest=sample.manifest_sha256,selection=proof,parent=worker.h3.AUDIT,shards=shards,model="qwen",
        arms=list(ARMS),menus=list(MENUS),rows=len(cases),counts=counts,checker=digest(__file__),
        dependencies={k:digest(worker.EXP/"e002"/(k+".py")) for k in ("inc_label_grid_check","inc_order_check",
                      "inc_counterpart_check","inc_parent","inc_score","scoring")},sha=hashes,
        note="J8 strict type. N rank1 uses paired V code offline. Angle in radians, norm error relative.",
        evidence="CPU reconstructed packed pixels and BF16 routes from saved groups. Tower and packed embedding hashes from GPU.",
        roll="Next raster tangent, local delivered pixel angle. Singleton and failed projections retain pixel.",
        roll_failed=sum(v["failed"] for v in doses),singletons=sum(v["singleton"] for v in summary if v["arm"]=="roll")))
    print(out,len(cases),counts)


if __name__=="__main__":
    run(**worker.h3.arguments(check=True))
