"""B6 CPU audit. Rebuild each projected target independently from scalar products.

The eight installed BF16 rows and one direction witness per affected pool
are attested by the worker. CPU verifies analytical relations in their Gram
matrix, assignments, positions, parent hashes, generations and cohort.
No language model or vision weights are loaded here.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np
import torch

from . import inc_counterpart_check as j4, inc_reflect as worker, inc_score as score, inc_window as j3
from .cohort import Sample
from .config import EOS, digest
from .inc_counterpart import read, require
from .inc_order_check import validate_answer
from .inc_parent import emit
from .main_table import candidates
from .runlog import tensor_digest, write_json

ARMS = ("base","self","reflect","rotated","reflect_rot","scale","unit_self","unit_reflect")


def ideals(g):
    """Each column represents a target in the basis of measured vectors.

    x and y are original and self-fill, d is a pooled misassigned increment.
    No BF16 output other than x,y is used to define these targets.
    """
    x,y,d = np.eye(9)[[0,1,8]]
    nx,ny = np.sqrt([g[0,0],g[1,1]])
    require(min(nx,ny)>0,"empty target")
    axial = g[0,1]/g[0,0]*x
    td = d-g[0,8]/g[0,0]*x
    tangent2 = g[1,1]-g[0,1]**2/g[0,0]
    require(tangent2>0 and td@g@td>0,"degenerate tangent")
    wrong = td*math.sqrt(tangent2/(td@g@td))
    minus = 2*axial-y
    return np.stack([x,y,minus,axial+wrong,axial-wrong,x*ny/nx,y*nx/ny,minus*nx/ny])


def geometry(proof,cells):
    error = j4.certificate(proof,cells)
    require(proof["moved"]["base"]==[] and proof["moved"]["self"]==proof["changed"]
            and set(proof["moved"])==set(ARMS) and all(ids==sorted(set(ids)&set(proof["changed"]))
            for ids in proof["moved"].values()),"outside intervention mask")
    rows = []
    for pool,raw in zip(proof["changed"],proof["gram"],strict=True):
        g = np.array(raw)
        require(g.shape==(9,9) and np.isfinite(g).all() and np.allclose(g,g.T)
                and np.linalg.eigvalsh(g).min()>=-1e-8*np.diag(g).max(),"invalid Gram matrix")
        target = ideals(g)
        norms = np.sqrt(g.diagonal())
        require(np.all(norms>0),"zero installed norm")
        def angle(x):
            return math.acos(float(np.clip(x,-1,1)))
        for i,arm in enumerate(ARMS):
            a = target[i]
            expected = math.sqrt(a@g@a)
            ideal_angle = angle((g[0]@a)/(norms[0]*expected))
            actual_angle = angle(g[0,i]/(norms[0]*norms[i]))
            diff = a-np.eye(9)[i]
            rounding = math.sqrt(max(0,diff@g@diff))/expected
            relative = norms[i]/expected-1
            # The BF16 rounding unit is 1/256. Include FP32 construction error.
            require(rounding<=1/256+1e-5 and abs(relative)<.004 and abs(actual_angle-ideal_angle)<.004,
                    "projection differs from target")
            ideal_l2 = math.sqrt(max(0,(a-target[0])@g@(a-target[0])))
            actual_l2 = math.sqrt(max(0,g[0,0]+g[i,i]-2*g[0,i]))
            moved = pool in proof["moved"][arm]
            require(moved==(actual_l2>0),"wrong changed-pool count")
            cos = None
            if actual_l2 and i>0:
                self_l2 = math.sqrt(g[1,1]+g[0,0]-2*g[1,0])
                cos = (g[i,1]-g[0,1]-g[i,0]+g[0,0])/(actual_l2*self_l2)
            rows.append(dict(arm=arm,pool=pool,n_cells=proof["pools"].count(pool),moved=int(moved),
                             cross_cell_l2_mae=error,norm=norms[i],ideal_norm=expected,norm_rel=relative,
                             angle=actual_angle,ideal_angle=ideal_angle,angle_error=actual_angle-ideal_angle,
                             l2=actual_l2,ideal_l2=ideal_l2,l2_error=actual_l2-ideal_l2,delta_cos=cos,
                             bf16_rel=rounding))
    return rows


def shard_info(sample,shard):
    root,wave = worker.owner(sample),shard.parent.name
    queue = root/f"config/{wave}.queue.json"
    snap = root/f"provenance/{wave}/source.json"
    cfg = read(queue)
    require(shard.parent.parent==root/"work" and cfg["stage"]==wave and cfg["run"]==str(root)
            and cfg["source_hash"]==digest(snap),"queue")
    job, = [j for j in cfg["jobs"] if j["run"]==str(shard)]
    latest = read(shard/"logs/latest.json")
    end = json.loads((shard/"logs/timing.jsonl").read_text().splitlines()[-1])
    path = shard/"answers/reflect.jsonl"
    pairfile = shard/"pairs.json"
    meta = shard/"provenance/reflect.json"
    ids,m,fp = read(pairfile),read(meta),digest(meta)
    model = m["model"]
    cmd = ["e002.inc_reflect","--source",str(sample.run),"--pairs",str(pairfile),"--model",model]
    files = read(snap)["files"]
    count = sum(len(sample.by_pair[i]) for i in ids)*len(ARMS)
    require(model in worker.PARENTS and latest["passed"] and latest["code"]==0 and latest["stage"]==wave
            and latest["name"]==job["name"]==shard.name and latest["argv"][-len(cmd):]==cmd==job["cmd"]
            and m==worker.metadata(sample,pairfile,model) and all(files[k]==v for k,v in m["files"].items())
            and m["manifest"]==job["data_sha256"] and m["pairs_sha"]==job["pairs_sha256"]
            and len(set(ids))==len(ids)==job["n"]>0 and end["event"]=="end" and end["status"]=="passed"
            and end["fingerprint"]==fp and end["notes"]["answers_sha"]==digest(path)
            and end["notes"]["expected"]==count,"shard provenance")
    return model,ids,path,dict(source=digest(snap),queue=digest(queue),meta=fp,pairs_sha=digest(pairfile),
                               rows=count,sha256=end["notes"]["answers_sha"])


def answer(row,lm,q):
    validate_answer(row,q)
    z = score.join(row,q)
    a = row["answer"]
    end = a["ids"][-1] in EOS
    require(a["text"]==lm.tok.decode(a["ids"],skip_special_tokens=True)
            and a["decode_first"]==(row["selection"]["endpoint"]+1 if a["steps"]>1 else None)
            and a["stop"]==("eos" if end else "limit") and (end or a["steps"]==q["max_new_tokens"])
            and not any(i in EOS for i in a["ids"][:-1]) and a["first_in_candidates"]==(z["first"] in candidates(q)),
            "bad decode")
    tokens,logits = a["top"]
    tied = {t for t,v in zip(tokens,logits) if v==logits[0]}
    if logits[-1]<logits[0]:
        keys = ["Yes","No"] if q["kind"]=="binary" else q["options"]
        votes = {t:z["scores"][k] for t,k in zip(candidates(q),keys) if t in tied}
        require(z["library"]==min(tied) and z["tie"]==(len(votes)>1)
                and z["first"]==(max(votes,key=votes.get) if len(votes)>1 else min(tied)),"BF16 choice")
    z["budget"] = (64,24)
    return z


def verify(q,lm,model,group,cache,info,old,locator,first,reference,fixed):
    """Check one question. Enforce identical visual slots across question kinds."""
    qid = q["question_id"]
    layout,inp = j4.layout(lm,model,q,cache)
    cells = layout["query_cells"]
    sel = group["base"]["selection"]
    hashes = sel["row_hashes"]
    require(inp==old["input"] and hashes[1]==tensor_digest(torch.tensor(layout["ref_anchors"]))
            and hashes[3]==tensor_digest(torch.tensor(cells)) and all(old["selection"][k]==sel[k] for k in
            ("row_hashes","template_sha256","pos_sha256","ref_anchors","query_cells",*info)),
            "parent or index mismatch")
    if model=="ad":
        require(all(old["selection"][k]==sel[k] for k in ("ref_z","query_z","ref_pixels","embeds_sha256","endpoint"))
                and old["selection"]["comparison"]=="off","changed AD inputs")
    else:
        require(sel["query_z"]==tensor_digest(cache["z"]) and hashes[2]==tensor_digest(cache["z"][cells]),
                "changed Qwen cells")
    rid = info["support_view_id"]
    require(reference.setdefault(rid,sel["ref_pixels"])==sel["ref_pixels"]
            and reference.setdefault((rid,model),sel["ref_z"])==sel["ref_z"],"reference changed")
    results,geo = {},[]
    signatures = {}
    for arm,r in group.items():
        s = r["selection"]
        require(r["arm"]==arm and r["model"]==model and r["test"]=="inc-reflect"
                and r["key"]==[arm,"base",qid] and r["variant"]=="base" and r["support"]=="R1"
                and r["asked_id"]==r["question_id"]==qid and r["input"]==inp and r["seconds"]>=0
                and r["replay"]==(first and arm=="base") and r["parent"]==locator
                and all(q[k]==r[k] for k in ("small_batch","defect_code"))
                and all(s[k]==v for k,v in {**layout,**info}.items()) and s["comparison"]=="off"
                and s["row_hashes"][1:]==hashes[1:] and all(s[k]==sel[k] for k in ("ref_z","ref_pixels","query_z"))
                and fixed.setdefault(arm,s["row_hashes"])==s["row_hashes"],"wrong identity, rows or positions")
        rh = s["row_hashes"][0]
        require(signatures.setdefault(rh,s["embeds_sha256"])==s["embeds_sha256"],"embedding mismatch")
        if arm=="base":
            require(all(r[k]==old[k] for k in ("answer","scores","margin","body_sha256"))
                    and ("reused_from" not in r if first else r.get("reused_from")==old["arm"] and r["seconds"]==0),
                    "replay or reuse differs")
        else:
            require("reused_from" not in r,"unexpected reuse")
        if arm=="base" and q["kind"]=="binary":
            proof = s["geometry"]
            require(proof["query_cells"]==hashes[2] and all(
                (group[a]["selection"]["row_hashes"][0]!=rh)==bool(proof["moved"][a]) for a in ARMS),
                "wrong geometry witness")
            geo = geometry(proof,cells)
        else:
            require("geometry" not in s,"duplicate geometry")
        results[arm] = answer(r,lm,q)
    require(len(set(signatures.values()))==len(signatures),"different rows produced identical embeddings")
    return results,cells,geo


def summarize(preds,pairs,items,geo):
    tables = defaultdict(list)
    for model in worker.PARENTS:
        cases = {}
        for a in ARMS:
            name = model+"."+a
            row,cases[name],products = score.metrics(name,preds[name],pairs,items,geo)
            tables["main"].append(dict(model=model,**row))
            tables["product"].extend(dict(model=model,**p) for p in products)
            for pid,d in cases[name].items():
                for tag in ("N","V"):
                    if tag+"_joint" in d:
                        d[tag+"_triple"] = d[tag+"_binary"]*d[tag+"_joint"]
                tables["cases"].append(dict(model=model,**d))
        for a,base in cases.items():
            for b,other in cases.items():
                if a!=b:
                    tables["flips"].extend(dict(model=model,reference=a,arm=b,**row) for row in score.compare(base,other))
    return tables


def run(args):
    sample = Sample(args.source.resolve(strict=True))
    out = args.out.resolve()
    require(not out.exists() and out.parent==worker.owner(sample)/"summary","use a new R summary folder")
    pairs = {p["pair_id"]:p for p in sample.pairs}
    questions = sample.by_question
    parents = {m:worker.originals(sample,m,questions) for m in worker.PARENTS}
    lms = {m:j4.tokenizer(m) for m in worker.PARENTS}
    preds,geo,pools = defaultdict(dict),{},[]
    shards,refs = {},{}
    missing = {m:set(pairs) for m in worker.PARENTS}
    for shard in args.runs:
        model,ids,path,attest = shard_info(sample,shard.resolve(strict=True))
        require(set(ids)<=missing[model],"duplicate or foreign pair")
        missing[model].difference_update(ids)
        shards[str(path)] = attest
        with path.open() as f:
            for pid in ids:
                pair = pairs[pid]
                for side,item in sample.sides(pair):
                    view = item["view_id"]
                    cache,info = j3.cache(sample,pair["support"]["R1"],item)
                    fixed = {}
                    for q in sample.questions_of(view):
                        qid = q["question_id"]
                        group = {a:json.loads(next(f)) for a in ARMS}
                        require(all(r["fingerprint"]==attest["meta"] for r in group.values()),"foreign row")
                        values,cells,doses = verify(q,lms[model],model,group,cache,info,*parents[model][qid],
                                                    pid==ids[0],refs,fixed)
                        require(geo.setdefault(view,cells)==cells,"different physical selection")
                        for arm,z in values.items():
                            preds[model+"."+arm][qid] = z
                        for d in doses:
                            d["arm"] = model+"."+d["arm"]
                            pools.append(dict(model=model,pair_id=pid,role=side,view_id=view,**d))
            require(next(f,None) is None,"extra answer")
    require(not any(missing.values()) and len(preds)==16 and len(geo)==360 and
            all(by.keys()==questions.keys() for by in preds.values()),"incomplete B6 coverage")
    tables = summarize(preds,pairs,sample.items,geo)
    tables["geometry"] = pools
    out.mkdir(parents=True,exist_ok=False)
    for name,rows in tables.items():
        emit(out/(name+".csv"),rows)
    write_json(out/"audit.json",dict(source=str(sample.run),manifest=sample.manifest_sha256,shards=shards,
        parents=worker.PARENTS,arms=list(preds),checker=digest(__file__),scorer=digest(score.__file__),
        j4_checker=digest(j4.__file__),sha={p.name:digest(p) for p in out.glob("*.csv")},
        n=len(pairs),questions=len(questions),rows=sum(len(x) for x in preds.values()),
        note="Per-pool geometry checked from GPU scalar products. AD rows and support images hash-attested."))
    print(out,len(preds),"arms",len(questions),"questions",len(pools),"pool witnesses")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--runs",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
