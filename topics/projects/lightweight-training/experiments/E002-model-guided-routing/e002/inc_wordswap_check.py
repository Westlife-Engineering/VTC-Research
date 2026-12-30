"""K9 CPU acceptance. Re-tokenize literal menu lines and rejoin J8 and K7.

GPU measurements attest the input tensors and the per-layer changed rows.
Reused answers have no new K9 attention traces and are not counted as replays.
"""
from collections import Counter, defaultdict
import json
import math

import numpy as np

from . import inc_wordswap as worker, inc_text_source_check as old
from .cohort import Sample
from .config import EXP, digest
from .inc_counterpart_check import answer, tokenizer
from .inc_label_inputs import MENUS, PARENTS, inputs, read, require
from .inc_parent import emit
from .inc_relay import selected
from .inc_wordswap import ARMS, ANCHORS, k7
from .questions import NONE
from .runlog import write_json

# Independent of the dispatcher's assignments.
MASK = {"000":"000","111":"111","W_only":"100","P_only":"010","W_drop":"011","P_drop":"101"}


def reader_rows(lm,q,b):
    """Reconstruct from the full rendered lines, without the worker's span lookup."""
    i,words,pre = b[1],[],[]
    for key,line in zip("ABCDEFGHI",q["body"].splitlines()[1:-1],strict=True):
        seq = lm.tok.encode(line+"\n",add_special_tokens=False)
        require(lm.tok.decode(seq[:2])==key+"." and lm.tok.decode(seq[-1:])=="\n"
                and lm.tok.decode(seq[2:-1])==" "+q["options"][key],"unknown line syntax")
        if q["menu"][key]!=NONE:
            n = len(seq)-3
            require(n in (1,2),"wrong word width")
            words.extend(range(i+2,i+2+n))
            pre.extend([i,i+1] if n==2 else [i+1])
        i += len(seq)
    require(i==b[2]+1 and len(words)==len(pre)==13 and len(set(words+pre))==26,
            "wrong reader layout")
    return [words,pre]


def verify(r,key,fp,prev,link,b,lm,base,ends,first,rows):
    arm,m,qid = key
    reuse,replay = arm in ANCHORS and not first,arm in ANCHORS and first
    refs = {a:ends[a,m,qid][1] for a in ANCHORS}
    parent = ends["111",m,qid][0]
    require(r["key"]==list(key) and r["arm"]==arm and r["variant"]==m and r["question_id"]==qid
            and r["status"]=="passed" and r["test"]=="inc-wordswap" and r["fingerprint"]==fp
            and r["bounds"]==b and r["readers"]==rows and r["replay"] is replay and r["parent"]==link
            and r["anchors"]==refs and r["source"]==parent["source"] and r["source"]==ends["000",m,qid][0]["source"]
            and math.isfinite(r["seconds"]) and r["seconds"]>=0
            and all(r[k]==prev[k]==parent[k] for k in (*k7.IDENTITY,"body_sha256","asked_id","input",
                                                        "selection","model","support")),"answer provenance")
    if arm in ANCHORS:
        require(k7.response(r)==k7.response(ends[key][0]),"K7 endpoint mismatch")
    if arm=="111":
        require(k7.response(r)==k7.response(prev),"J8 mismatch")
    if arm=="000":
        require(r["ordinary"]==k7.response(r) and r["source"]["steps"]==r["answer"]["steps"]
                and math.isfinite(r["ordinary_seconds"]) and r["ordinary_seconds"]>=0,"donor replay mismatch")
    else:
        require("ordinary" not in r and "ordinary_seconds" not in r,"unexpected ordinary")
    if reuse:
        require(r["seconds"]==0 and r["reused_from"]==refs[arm] and "trace" not in r,"false reuse")
        counts = None
    else:
        require("reused_from" not in r and all(r["trace"][k]==parent["trace"][k] for k in ("kv_diff","live")),
                "wrong measured trajectory")
        # K7's count checker needs interval lengths only. The row identities
        # were reconstructed independently above and checked against the log.
        counts = old.trace_evidence(dict(r,arm=MASK[arm],bounds=[105,118,131,b[-1]]))
    return answer(r,lm,base),counts


def shard(sample,folder,proof):
    root,wave = sample.run.parent,folder.parent.name
    require(folder.parents[1]==root/"work", "foreign run")
    split = folder/"pairs.json"
    batch = selected(sample,split)
    meta = folder/"provenance/wordswap.json"
    m,fp = read(meta),digest(meta)
    model = m["model"]
    cfg = root/f"config/{wave}.queue.json"
    snap = root/f"provenance/{wave}/source.json"
    files,queue = read(snap)["files"],read(cfg)
    job, = [j for j in queue["jobs"] if j["run"]==str(folder)]
    cmd = ["e002.inc_wordswap","--source",str(sample.run),"--pairs",str(split),"--model",model]
    latest = read(folder/"logs/latest.json")
    end = json.loads((folder/"logs/timing.jsonl").read_text().splitlines()[-1])
    path = folder/"answers/wordswap.jsonl"
    sha,n = digest(path),24*len(batch)
    require(queue["stage"]==wave and queue["run"]==str(root) and queue["source_hash"]==digest(snap)
            and job["cmd"]==cmd==latest["argv"][-len(cmd):] and job["name"]==folder.name==latest["name"]
            and latest["passed"] and latest["code"]==0 and latest["stage"]==wave
            and job["n"]==len(batch) and job["pairs_sha256"]==m["pairs_sha"]
            and job["data_sha256"]==sample.manifest_sha256 and model in PARENTS
            and m==worker.metadata(sample,split,model,proof) and all(files[k]==v for k,v in m["files"].items())
            and end["event"]=="end" and end["status"]=="passed" and end["fingerprint"]==fp
            and end["notes"]==dict(expected=n,answers_sha=sha,parent=worker.PARENT),
            "shard provenance or completion")
    return model,batch,path,dict(source=digest(snap),queue=digest(cfg),meta=fp,pairs_sha=digest(split),
                                model=model,rows=n,sha256=sha)


def run(source,runs,out):
    sample = Sample(source.resolve(strict=True))
    out = out.resolve()
    require(not out.exists() and out.parent==sample.run.parent/"summary", "unsafe output")
    menus,qs,coords,proof = inputs(sample)
    originals = {m:k7.originals(sample,m,qs,proof) for m in PARENTS}
    anchors = {m:worker.anchors(sample,m,sample.pairs,proof) for m in PARENTS}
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
            for idx,p in enumerate(batch):
                pid = p["pair_id"]
                require(pid in missing[model], "duplicate pair")
                missing[model].remove(pid)
                d = old.successor(sample,p)
                donor = old.raster(originals[model],d["normal"]["view_id"])
                v = sample.items[p["visible"]["view_id"]]
                cov = np.asarray(v["coverage"],float).ravel()
                require(cov.shape==(576,) and np.isfinite(cov).all() and cov.min()>=0 and cov.sum()>0, "coverage")
                src, = [t for t in sample.by_pair[menus[pid]] if t["kind"]=="type" and t["role"]=="normal"]
                order = list(src["menu"].values())
                for side,item in sample.sides(p):
                    qid = item["view_id"]+"::type"
                    data = coords[item["view_id"]+"::binary"]
                    live = old.raster(originals[model],item["view_id"])
                    common = []
                    for m,q in qs[qid].items():
                        require(list(q["menu"].values())==(order if m=="base" else order[1:]+order[:1])
                                and q["menu"][q["truth_letter"]]==q["truth_semantic"]==
                                (v["defect_code"] if side=="visible" else NONE), "common menu or truth")
                        prev,link = originals[model]["SS",m,qid]
                        b = old.layout(lm,model,q,p,menus[pid],data,prev)
                        cells = prev["selection"]["query_cells"]
                        coverage = float(cov[cells].sum()/cov.sum()) if side=="visible" else None
                        readers = reader_rows(lm,q,b)
                        initial = None
                        for arm in ARMS:
                            line += 1
                            r = json.loads(next(stream))
                            z,counts = verify(r,(arm,m,qid),evidence["meta"],prev,link,b,lm,qs[qid]["base"],
                                              anchors[model],idx==0,readers)
                            if arm=="000":
                                old.verify_donor(r["source"],live,donor,d["pair_id"],r["selection"])
                                totals[model]["ordinary"] += 1
                            if counts is None:
                                totals[model]["reused"] += 1
                            else:
                                if initial is None:
                                    initial = counts[0,0]
                                require(np.array_equal(counts[0,0],initial),"first-layer query changed")
                                dose[model,arm] += counts
                                totals[model]["replays" if r["replay"] else "new"] += 1
                            case = old.case(r,z,p,v,path,line,coverage)
                            case.update(reused=int(counts is None))
                            cases.append(case)
                        common.append((r["source"]["selection"]["row_hashes"],r["source"]["kv"],r["trace"]["live"]))
                    require(common[0]==common[1],"changed image operand with menu")
            require(line==evidence["rows"] and not stream.read().strip(),"extra or missing record")
    require(not any(missing.values()) and len(cases)==17280,"incomplete K9 sample")
    traces = []
    for model,c in totals.items():
        n = sum(sh["model"]==model for sh in shards.values())
        require(c==dict(new=5760,replays=8*n,reused=2880-8*n,ordinary=1440),"K9 accounting")
        for arm in ARMS:
            z = dose[model,arm]
            require(z[:,0].min()>0,"inert reader group across measured sample")
            for i,(diff,vs_live,vs_donor) in enumerate(z,1):
                for j,name in enumerate(("words","prefix","rest")):
                    traces.append(dict(model=model,arm=arm,layer=i,reader=name,
                                       answers=4*n if arm in ANCHORS else 1440,
                                       differing_rows=int(diff[j]),vs_live=int(vs_live[j]),vs_donor=int(vs_donor[j])))
    out.mkdir(exist_ok=False)
    hashes = {}
    for name,rows in (("cases.csv",cases),("trace.csv",traces)):
        emit(out/name,rows)
        hashes[name] = digest(out/name)
    write_json(out/"audit.json",dict(schema="e002/wordswap-checked-v1",source=str(sample.run),
        manifest=sample.manifest_sha256,selection=proof,parent=k7.AUDIT,k7=worker.PARENT,shards=shards,
        arms=list(ARMS),bits=MASK,menus=list(MENUS),rows=len(cases),counts=totals,checker=digest(__file__),
        dependencies={k:digest(EXP/"e002"/(k+".py")) for k in ("inc_text_source_check","inc_label_grid_check",
                      "inc_counterpart_check","inc_parent","inc_score","scoring")},sha=hashes,
        note="Readouts relative to original labels. Mixed responses have no assigned ground truth.",
        trace="W, P and remaining post-image rows. Only measured trajectories count.",
        counts_note="Ordinary N-prime capture is additional to six arms. Replays cover first pairs."))
    print(out,len(cases),totals)


if __name__=="__main__":
    run(**k7.j8.arguments(check=True))
