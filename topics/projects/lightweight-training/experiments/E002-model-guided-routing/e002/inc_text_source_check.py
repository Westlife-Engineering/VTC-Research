"""K7 CPU acceptance. Rebuild the graph, both menus and SS coordinates.

The two full raster hashes point into J8. Selected donor tensor and cache
digests and changed-row counts are device attestations. Check them across
arms and across menus, and independently recover every strict J8 readout.
"""
from collections import Counter, defaultdict
from functools import lru_cache
import json
import math
import re

import numpy as np

from . import inc_label_grid_check as j8, inc_text_source as worker
from .cohort import Sample
from .config import EXP, VISION_END, digest
from .inc_camera_inputs import token
from .inc_counterpart_check import answer, tokenizer
from .inc_label_inputs import MENUS, PARENTS, inputs, read, require
from .inc_parent import emit
from .inc_relay import selected
from .inc_text_source_attention import ARMS, LAYERS
from .questions import NONE
from .runlog import write_json


def shard(sample,folder,proof):
    root,wave = sample.run.parent,folder.parent.name
    require(folder.parents[1]==root/"work", "foreign run")
    split = folder/"pairs.json"
    batch = selected(sample,split)
    meta = folder/"provenance/text-source.json"
    m,fp = read(meta),digest(meta)
    model = m["model"]
    cfg = root/f"config/{wave}.queue.json"
    snap = root/f"provenance/{wave}/source.json"
    files,queue = read(snap)["files"],read(cfg)
    job, = [j for j in queue["jobs"] if j["run"]==str(folder)]
    cmd = ["e002.inc_text_source","--source",str(sample.run),"--pairs",str(split),"--model",model]
    latest = read(folder/"logs/latest.json")
    end = json.loads((folder/"logs/timing.jsonl").read_text().splitlines()[-1])
    path = folder/"answers/text-source.jsonl"
    sha,n = digest(path),32*len(batch)
    require(queue["stage"]==wave and queue["run"]==str(root) and queue["source_hash"]==digest(snap)
            and job["cmd"]==cmd==latest["argv"][-len(cmd):] and job["name"]==folder.name==latest["name"]
            and latest["passed"] and latest["code"]==0 and latest["stage"]==wave
            and job["n"]==len(batch) and job["pairs_sha256"]==m["pairs_sha"]
            and job["data_sha256"]==sample.manifest_sha256 and model in PARENTS
            and m==worker.metadata(sample,split,model,proof) and all(files[k]==v for k,v in m["files"].items())
            and end["event"]=="end" and end["status"]=="passed" and end["fingerprint"]==fp
            and end["notes"]==dict(expected=n,answers_sha=sha,parent=worker.AUDIT),
            "shard provenance or completion")
    return model,batch,path,dict(source=digest(snap),queue=digest(cfg),meta=fp,pairs_sha=digest(split),
                                model=model,rows=n,sha256=sha)


def successor(sample,p):
    # Reconstruct a single cyclic successor independently from the full 360 pairs.
    peers = [z for z in sample.pairs if z["camera"]==p["camera"] and z["product"]==p["product"]]
    require(len(peers)==4 and all(x["support"]["R1"]==p["support"]["R1"] for x in peers),
            "wrong support stratum")
    after = [z for z in peers if z["pair_id"]>p["pair_id"]]
    d = min(after or peers,key=lambda z:z["pair_id"])
    require(d["normal"]["visibility"]=="normal" and d["normal"]["view_id"]!=p["support"]["R1"]
            and d["normal"]["group_id"] not in {p["normal"]["group_id"],p["visible"]["group_id"]},
            "wrong normal source")
    return d


@lru_cache(maxsize=512)
def bounds(lm,model,body):
    width = 676 if model=="ad" else 576
    full = lm.ids_for(lm.template(body),[width,width])[0].tolist()
    offset = 2*width-88
    lines = body.split("\n")
    require(len(lines)==11 and lines[-1].startswith("Answer ") and full[105+offset]==VISION_END,
            "type menu structure")
    # Locate all nine complete lines from token IDs, independent of Packed.option_rows.
    block = []
    for letter,line in zip("ABCDEFGHI",lines[1:-1],strict=True):
        require(line.startswith(letter+". "), "option order")
        block.extend(lm.tok.encode(line+"\n",add_special_tokens=False))
    i, = [i for i in range(105+offset,len(full)) if full[i:i+len(block)]==block]
    require(lm.tok.decode(block[-1:])=="\n", "terminal newline")
    return [105,i-offset,i-offset+len(block)-1,len(full)-offset]


def layout(lm,model,q,p,menu_pair,data,prev):
    a = data["choices"]["a"]
    cells = a["cells"]
    rid = p["support"]["R1"]
    require(a["donor"]==rid and data["qid"]==q["view_id"]+"::binary"
            and cells==sorted(sorted(range(576),key=lambda i:(-a["dev"][i],i))[:24]), "wrong J7 assignment")
    s,inp = j8.layout(lm,model,q,"SS",cells)
    s.update(menu_pair_id=menu_pair,support="R1",support_view_id=rid,selector_sha=token(data),
             query_pixels=data["query_pixels"],comparison="off" if model=="ad" else "absent")
    require(all(prev["selection"][k]==v for k,v in s.items()) and inp==prev["input"], "J8 layout mismatch")
    b = bounds(lm,model,q["body"])
    require(b[3]==inp["length"] and b[2]-b[1]==inp["option_tokens"], "wrong menu extent")
    return b


def raster(old,view):
    dd,link = old["DD","base",view+"::type"]
    s = dd["selection"]
    return dict(view_id=view,pixels=s["query_pixels"],raster=s["row_hashes"][::2],parent=link)


def sha(x):
    return isinstance(x,str) and bool(re.fullmatch("[0-9a-f]{64}",x))


def verify_donor(s,live,donor,dp,sel):
    require(s["live"]==live and s["donor"]==donor and s["donor_pair"]==dp
            and live["raster"][0]==donor["raster"][0] and live["pixels"]!=donor["pixels"]
            and live["pixels"]==sel["query_pixels"] and s["steps"]>0, "wrong donor or raster")
    alt = s["selection"]
    hashes = alt["row_hashes"]
    require(alt==dict(sel,query_pixels=donor["pixels"],embeds_sha256=alt["embeds_sha256"],
                      row_hashes=sel["row_hashes"][:2]+[hashes[2],sel["row_hashes"][3]])
            and hashes[2]!=sel["row_hashes"][2] and sel["embeds_sha256"]!=alt["embeds_sha256"]
            and sha(hashes[2]) and sha(alt["embeds_sha256"]), "donor image altered other rows or positions")


def trace_evidence(r):
    arm,t,s,b = r["arm"],r["trace"],r["source"],r["bounds"]
    require(t["cache_checked"] is True and t["cache_source"]==arm[-1] and t["steps"]==r["answer"]["steps"]
            and len(t["kv_diff"])==len(t["changed"])==LAYERS and len(s["kv"])==len(t["live"])==2
            and len(set(s["kv"]+t["live"]))==4 and all(sha(v) for v in s["kv"]+t["live"]),
            "unverified donor or decode")
    # Axis 1 is the difference between two stock calls. Axes 2 and 3
    # compare the routed result against the original and donor respectively.
    sizes = np.diff(b)
    kv = np.asarray(t["kv_diff"])
    z = np.asarray(t["changed"])
    require(kv.shape==(28,2) and kv.dtype.kind=="i" and 0<kv.min()<=kv.max()<=24
            and z.shape==(28,3,3) and z.dtype.kind=="i" and z.min()>=0 and (z<=sizes).all(),
            "invalid counts")
    mask = np.array([int(bit) for bit in arm])
    require((z[:,1]==z[:,0]*(1-mask)).all() and (z[:,2]==z[:,0]*mask).all(),
            "wrong reader source")
    return z


def verify(r,key,fp,prev,link,b,lm,base):
    arm,m,qid = key
    require(r["key"]==list(key) and r["arm"]==arm and r["variant"]==m and r["question_id"]==qid
            and r["status"]=="passed" and r["test"]=="inc-text-source" and r["fingerprint"]==fp
            and r["bounds"]==b and r["replay"]==(arm=="111") and r["parent"]==link
            and math.isfinite(r["seconds"]) and r["seconds"]>=0 and "reused_from" not in r
            and all(r[k]==prev[k] for k in (*worker.IDENTITY,"body_sha256","asked_id","input",
                                               "selection","model","support")), "answer provenance")
    if arm=="111":
        require(all(r[k]==prev[k] for k in worker.RESPONSE), "J8 SS mismatch")
    if arm=="000":
        require(r["ordinary"]=={k:r[k] for k in worker.RESPONSE}
                and r["source"]["steps"]==r["answer"]["steps"] and math.isfinite(r["ordinary_seconds"])
                and r["ordinary_seconds"]>=0, "ordinary donor mismatch")
    else:
        require("ordinary" not in r and "ordinary_seconds" not in r, "unexpected endpoint")
    return answer(r,lm,base)


def crosscheck(rows,counts):
    """A later reader cannot affect an earlier one. Layer 1 has no text history yet."""
    require(list(rows)==list(ARMS), "incomplete interventions")
    first = rows["000"]
    prefixes = {}
    for arm,r in rows.items():
        require(r["source"]==first["source"] and r["trace"]["live"]==first["trace"]["live"]
                and r["trace"]["kv_diff"]==first["trace"]["kv_diff"]
                and np.array_equal(counts[arm][0,0],counts["000"][0,0]), "changed image or initial query")
        for j in (0,1):
            prefix = arm[:j+1]
            x = counts[arm][:,0,j]
            require(np.array_equal(prefixes.setdefault(prefix,x),x), "earlier group changed with future bit")
    return first["source"]["selection"]["row_hashes"],first["source"]["kv"],first["trace"]["live"]


def case(r,z,p,v,path,line,coverage):
    s = r["selection"]
    return dict(arm=r["arm"],model=r["model"],menu=r["variant"],role=r["role"][0].upper(),
                product=p["product"],camera=p["camera"],pair_id=p["pair_id"],batch=p["batch"],
                code=v["defect_code"],bin=v["area_bin"],question_id=r["question_id"],menu_pair_id=s["menu_pair_id"],
                truth=r["truth_semantic"],truth_letter=z["letter"],coverage=coverage,path=str(path),line=line,
                replay=int(r["replay"]),reused=0,**j8.semantic(z,v["defect_code"]),
                donor_pair=r["source"]["donor_pair"],donor_view=r["source"]["donor"]["view_id"],
                first_token=z["first"],library_token=z["library"],steps=z["steps"],seconds=r["seconds"],
                ordinary_seconds=r.get("ordinary_seconds"))


def run(source,runs,out):
    sample = Sample(source.resolve(strict=True))
    out = out.resolve()
    require(not out.exists() and out.parent==sample.run.parent/"summary", "unsafe output")
    menus,qs,coords,proof = inputs(sample)
    old = {m:worker.originals(sample,m,qs,proof) for m in PARENTS}
    lms = {m:tokenizer(m) for m in PARENTS}
    missing = {m:set(menus) for m in PARENTS}
    totals = {m:Counter() for m in PARENTS}
    dose = defaultdict(lambda:np.zeros((28,3,3),dtype=np.int64))
    shards,cases = {},[]
    for folder in runs:
        model,batch,path,evidence = shard(sample,folder.resolve(strict=True),proof)
        lm = lms[model]
        shards[str(path)] = evidence
        with path.open() as stream:
            line = 0
            for p in batch:
                pid = p["pair_id"]
                require(pid in missing[model], "duplicate pair")
                missing[model].remove(pid)
                d = successor(sample,p)
                donor = raster(old[model],d["normal"]["view_id"])
                v = sample.items[p["visible"]["view_id"]]
                cov = np.asarray(v["coverage"],float).ravel()
                require(cov.shape==(576,) and np.isfinite(cov).all() and cov.min()>=0 and cov.sum()>0, "coverage")
                src, = [t for t in sample.by_pair[menus[pid]] if t["kind"]=="type" and t["role"]=="normal"]
                order = list(src["menu"].values())
                for side,item in sample.sides(p):
                    qid = item["view_id"]+"::type"
                    data = coords[item["view_id"]+"::binary"]
                    live = raster(old[model],item["view_id"])
                    common = []
                    for m,q in qs[qid].items():
                        require(list(q["menu"].values())==(order if m=="base" else order[1:]+order[:1])
                                and q["menu"][q["truth_letter"]]==q["truth_semantic"]==
                                (v["defect_code"] if side=="visible" else NONE), "common menu or truth")
                        prev,link = old[model]["SS",m,qid]
                        b = layout(lm,model,q,p,menus[pid],data,prev)
                        cells = prev["selection"]["query_cells"]
                        coverage = float(cov[cells].sum()/cov.sum()) if side=="visible" else None
                        rows,counts = {},{}
                        for arm in ARMS:
                            line += 1
                            r = rows[arm] = json.loads(next(stream))
                            z = verify(r,(arm,m,qid),evidence["meta"],prev,link,b,lm,qs[qid]["base"])
                            if arm=="000":
                                verify_donor(r["source"],live,donor,d["pair_id"],r["selection"])
                                totals[model]["ordinary"] += 1
                            counts[arm] = trace_evidence(r)
                            dose[model,arm] += counts[arm]
                            totals[model]["replays" if r["replay"] else "new"] += 1
                            cases.append(case(r,z,p,v,path,line,coverage))
                        common.append(crosscheck(rows,counts))
                    require(common[0]==common[1], "query inputs or KV changed with menu")
            require(line==evidence["rows"] and not stream.read().strip(), "extra or missing record")
    require(not any(missing.values()) and len(cases)==23040
            and all(c==dict(new=10080,replays=1440,ordinary=1440) for c in totals.values()),
            "incomplete K7 sample")
    traces = []
    for (model,arm),z in sorted(dose.items()):
        require(z[:,0].min()>0, "inert reader group across the entire sample")
        for i,(diff,vs_live,vs_donor) in enumerate(z,1):
            for j,name in enumerate(("stem","menu","tail")):
                traces.append(dict(model=model,arm=arm,layer=i,reader=name,answers=1440,
                                   differing_rows=int(diff[j]),vs_live=int(vs_live[j]),vs_donor=int(vs_donor[j])))
    out.mkdir(exist_ok=False)
    hashes = {}
    for name,rows in (("cases.csv",cases),("trace.csv",traces)):
        emit(out/name,rows)
        hashes[name] = digest(out/name)
    write_json(out/"audit.json",dict(schema="e002/text-source-checked-v1",source=str(sample.run),
        manifest=sample.manifest_sha256,selection=proof,parent=worker.AUDIT,shards=shards,
        arms=list(ARMS),menus=list(MENUS),rows=len(cases),counts=totals,checker=digest(__file__),
        dependencies={k:digest(EXP/"e002"/(k+".py")) for k in ("inc_label_grid_check","inc_order_check",
                      "inc_counterpart_check","inc_parent","inc_score","scoring")},sha=hashes,
        note="J8 strict readouts relative to original labels. Mixed and donor outputs are counterfactual.",
        trace="Per-layer changed rows in paired SDPA calls on live states. Cache and raster digests attested on GPU.",
        counts_note="ordinary is additional donor generation outside the eight arms, one per view and menu."))
    print(out,len(cases),totals)


if __name__=="__main__":
    run(**worker.j8.arguments(check=True))
