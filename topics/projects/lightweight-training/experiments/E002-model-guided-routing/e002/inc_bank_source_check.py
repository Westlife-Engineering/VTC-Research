"""CPU acceptance of J9. Rebuild R2 selections and positions, verify D6.7 endpoints.

Visual pools and KV tensors are attested against previously accepted hashes,
without model weights. No layer measurements are imputed for reused c0 rows.
"""
import argparse
from collections import Counter, defaultdict
import csv
import math
from pathlib import Path

import torch

from . import inc_bank_source as worker, inc_few_readers as few, inc_score as score
from .cohort import Sample, read_lines
from .config import YES, NO, digest
from .images import load
from .inc_bank_inputs import (ARMS, AUDIT, BASE, BANK, PARENTS, READERS, allocation, check_bank,
                              keys, prior, selection, selector)
from .inc_few_readers_check import evaluate, verify_trace
from .inc_order_check import positions
from .inc_parent import emit
from .inc_relay import selected
from .inc_source_swap import indexes, read, require
from .inc_source_swap_check import layout, tokenizer, verify_decode
from .runlog import tensor_digest, write_json


def physical(lm,q,entry,base,v,vi):
    full,ids,_,end = layout(lm,"qwen",q["body"])
    raw = dict(full,rows_ref=16,rows_query=12,length=28+full["text_tokens"],query_index=(593+vi).tolist())
    anchors = torch.arange(576).reshape(24,24)[::6,::6].reshape(-1)
    pos = positions(vi,raw["length"]+60)
    old = base["selection"]
    require(base["input"]==raw and old["template_sha256"]==ids and old["pos_sha256"]==tensor_digest(pos)
            and pos.size(2)==raw["length"] and int(pos.max())==end and old["query_mode"]=="core12"
            and old["ref_mode"]=="pool" and old["ref_anchors"]==anchors.tolist()
            and old["query_cells"]==vi.tolist()==entry["cells"]
            and old["row_hashes"][1:]==[tensor_digest(t) for t in (anchors,v,vi)], "physical R2 input")
    return end


def verify_parent(row,first,parents):
    arm,qid = row["arm"],row["question_id"]
    replay = first and arm in PARENTS
    reused = not first and arm in PARENTS
    require(row["replay"] is replay and ("reused_from" in row)==reused and row["diagnostic"]==(arm not in PARENTS),
            "wrong reuse policy")
    if arm not in PARENTS:
        require(row["parent"] is None, "foreign parent")
        return "new"
    parent,link = parents["R2",PARENTS[arm],qid]
    require(row["parent"]==link, "wrong parent locator")
    worker.same(row,parent)
    if reused:
        require(row["reused_from"]==parent["key"] and row["seconds"]==0., "reuse cost or key")
    if arm=="cc" or reused:
        require(row.get("few")==parent.get("few"), "changed parent dose")
    return "replays" if replay else "reused"


def dose(row,refs):
    trace = row.get("few")
    rid = row["selection"]["bank_id"]
    if row["arm"]=="c0" and not row["replay"]:
        require(trace is None, "imputed c0 trace")
        return None
    require(trace is not None and trace["offsets"]==READERS and trace["rows"]==list(range(33,45)),
            "reader positions")
    check_bank(trace,rid,refs)
    # BASE in D6.7 was an identity probe on four readers. Here all twelve
    # receive that identity probe. In both cases the short SDPA output survives.
    unwrapped = dict(row,arm=BANK if rid else BASE)
    values = verify_trace(unwrapped,dict(high=READERS),{})
    require(bool((values[:,4]>0).eq(values[:,5]>0).all()) and
            (rid is not None or torch.equal(values[:,0],values[:,1])), "invalid BF16 dose")
    return values


def validate(row, q, sel, raw, lm, embedded):
    arm = row["arm"]
    s = row["selection"]
    sha = s["embeds_sha256"]
    require(len(bytes.fromhex(sha))==32 and embedded.setdefault(arm[0],sha)==sha
            and s==dict(sel,embeds_sha256=sha) and row["input"]==raw and row["support"]==s["support"]
            and row["variant"]=="r2" and row["question_id"]==row["asked_id"]==q["question_id"]
            and all(row[k]==q[k] for k in ("small_batch","defect_code")), "selection, support or input")
    tokens,logits = row["answer"]["top"]
    require(len(set(tokens))==len(tokens)==len(logits)==5 and all(math.isfinite(t) for t in logits)
            and logits==sorted(logits,reverse=True) and logits[0]>logits[-1], "incomplete BF16 top")
    z = verify_decode(row,q,lm)
    z["budget"] = (16,12)
    return z


def shard(sample,job,files,stage):
    folder = sample.run.parent/"work"/stage/job["name"]
    args = worker.arguments(job["cmd"][1:])
    require(folder.resolve()==folder==Path(job["run"]) and folder.parent.name==stage
            and args.source==sample.run and args.pairs==folder/"pairs.json", "shard path")
    batch = selected(sample,args.pairs)
    meta_file = folder/"provenance/bank_source.json"
    meta,fp = read(meta_file),digest(meta_file)
    require(meta==worker.metadata(sample,args.pairs) and all(files[k]==v for k,v in meta["files"].items())
            and len(batch)==job["n"] and meta["pairs_sha"]==job["pairs_sha256"]
            and sample.manifest_sha256==job["data_sha256"], "shard fingerprint")
    latest = read(folder/"logs/latest.json")
    log = Path(latest["log"])
    require(latest["passed"] and latest["code"]==0 and latest["stage"]==stage
            and latest["name"]==folder.name and latest["argv"][-len(job["cmd"]):]==job["cmd"]
            and log.resolve(strict=True).parent==folder/"logs", "worker exit or command")
    file = folder/"answers/bank_source.jsonl"
    sha = digest(file)
    rows = read_lines(file)
    require([tuple(r["key"]) for r in rows]==keys(batch)
            and all(r["fingerprint"]==fp and r["test"]=="inc-bank-source" and r["status"]=="passed"
                    and r["key"]==[r["arm"],r["variant"],r["question_id"]] for r in rows), "raw keys")
    timing = folder/"logs/timing.jsonl"
    end = read_lines(timing)[-1]
    counts = end["counts"]
    require(end["event"]=="end" and end["status"]=="passed" and end["fingerprint"]==fp
            and end["notes"]==dict(expected=len(rows),answers_sha=sha) and counts["pairs"]==len(batch)
            and counts["previous"]+counts.get("records",0)==len(rows)
            and counts.get("generations",0)+counts.get("reused",0)==counts.get("records",0)
            and counts["bank_builds"]==counts["ref_vision"]==5*len(batch)
            and counts["bank_tokens"]==591*counts["bank_builds"] and counts["cache_hits"]==2*len(batch),
            "incomplete worker ledger")
    proof = dict(meta=fp,sha256=sha,rows=len(rows),pairs_sha=digest(args.pairs),timing=digest(timing),
                 latest=digest(folder/"logs/latest.json"),log=digest(log))
    return batch,rows,file,proof


def summarise(sample,scores,entries,layers,questions):
    tables = dict(main=[],batch=[],cases=[],product=[],questions=questions,layers=[],flips=[])
    geo = {v:r["cells"] for v,r in entries.items()}
    results = {}
    for arm in ARMS:
        require(len(scores[arm])==720 and len(layers[arm])==(sum(r["replay"] for r in questions if r["arm"]==arm)
                if arm=="c0" else 720), "missing scores or doses")
        main,batches,cases,products = evaluate(arm,scores[arm],sample,geo)
        main.update(bank_rows=0 if arm.endswith("0") else 576)
        tables["main"].append(main)
        tables["batch"].extend(batches)
        tables["cases"].extend(cases.values())
        # Keep the same per-batch leave-product-out decisions as cases.csv.
        for p in products:
            group = [r for r in cases.values() if r["product"]==p["product"]]
            p["gate_scope"] = "per_batch"
            for target in (5,10):
                del p[f"t{target}"]
                for col in ("hit","fp"):
                    key = f"{col}{target}"
                    p[key] = sum(r[key] for r in group)
            tables["product"].append(p)
        results[arm] = cases
        for j,t in enumerate(torch.stack(layers[arm]).transpose(0,1),1):
            tables["layers"].append(dict(arm=arm,layer=j,n=len(t),scope="replay" if arm=="c0" else "all",
                max_error=float(t[:,2].max()),**dict(zip(few.METRICS,t.mean(0).tolist()))))
    for base,left in results.items():
        for alt,right in results.items():
            if base!=alt:
                tables["flips"].extend(dict(reference=base,arm=alt,**z) for z in score.compare(left,right))
    with (sample.run.parent/"summary/few/main.csv").open() as f:
        old = {r["arm"]:r for r in csv.DictReader(f)}
    for m in tables["main"]:
        if m["arm"] in PARENTS:
            prior_row = old[PARENTS[m["arm"]]+".r2"]
            require(all(str(x)==prior_row[k] for k,x in m.items() if k not in ("arm","budget","bank_rows")),
                    "D6.7 aggregate changed")
    return tables


def run(root,stage,out):
    root,out = root.resolve(strict=True),out.resolve()
    require(out.is_relative_to(root/"summary") and not out.exists() and Path(stage).name==stage, "output or stage")
    queue = root/f"config/{stage}.queue.json"
    snapshot = root/f"provenance/{stage}/source.json"
    cfg,snap = read(queue),read(snapshot)
    require(cfg["source_hash"]==digest(snapshot) and cfg["run"]==str(root) and cfg["stage"]==stage
            and digest(snapshot.with_name("source.tar.gz"))==snap["tar_sha256"], "queue or snapshot")
    sample = Sample(root/"dataset")
    donors = allocation(sample)
    index,refhash = indexes(sample)
    parents,refs,entries = prior(sample)
    lm = tokenizer("qwen")
    pixels = {rid:tensor_digest(load(sample.support_image(rid))[0]) for rid in refs}
    require(len(set(pixels.values()))==len(set(refhash.values()))==180, "non-unique donors")
    seen,shards,counts = set(),{},Counter()
    scores,layers = defaultdict(dict),defaultdict(list)
    questions,coincident = [],[]
    for job in cfg["jobs"]:
        if job["cmd"][0]!="e002.inc_bank_source":
            continue
        batch,rows,file,proof = shard(sample,job,snap["files"],stage)
        shards[str(file)] = proof
        for pair in batch:
            pid = pair["pair_id"]
            require(pid not in seen, "duplicate pair")
            seen.add(pid)
        for i,row in enumerate(rows,1):
            arm,qid = row["arm"],row["question_id"]
            q = sample.by_question[qid]
            view,pid = q["view_id"],q["pair_id"]
            base = parents["R2",BASE,qid][0]
            query = index["R2",view]
            if arm==ARMS[0]:
                embedded = {}
                v,vi = selector(sample,sample.items[view],query,entries[view],"cpu")
                end = physical(lm,q,entries[view],base,v,vi)
            sel = selection(base,arm,donors[pid],refs,refhash,pixels,query)
            sel.update(endpoint=end)
            z = validate(row,q,sel,base["input"],lm,embedded)
            if arm==ARMS[-1]:
                require(len(set(embedded.values()))==5, "repeated short pool")
            state = verify_parent(row,pid==batch[0]["pair_id"],parents)
            counts[state] += 1
            t = dose(row,refs)
            if t is not None:
                layers[arm].append(t)
            if arm in ("a0","aa"):
                r1,loc = parents["R1",BASE if arm=="a0" else BANK,qid]
                if r1["selection"]["query_cells"]==sel["query_cells"]:
                    require(r1["selection"]["row_hashes"]==sel["row_hashes"], "R1 input collision")
                    worker.same(row,r1)
                    coincident.append(dict(question_id=qid,arm=arm,source=loc))
            scores[arm][qid] = z
            questions.append(dict(arm=arm,question_id=qid,pair_id=pid,role=q["role"],file=str(file),line=i,
                state=state,replay=row["replay"],selector=sel["selector_id"],pool=sel["support_view_id"],
                bank=sel["bank_id"],first=z["first-token"],strict=z["strict"],period=z["period"],
                library={YES:"Yes",NO:"No"}.get(z["library"]),tie=z["tie"],changed=z["changed_tie"],m=z["m"]))
    require(seen==donors.keys() and counts==Counter(new=22*720,replays=4*len(shards),reused=1440-4*len(shards)),
            "cohort or endpoint counts")
    require(digest(root/"summary/few/main.csv")==read(root/"summary/few/audit.json")["sha"]["main.csv"],
            "D6.7 table changed")
    tables = summarise(sample,scores,entries,layers,questions)
    out.mkdir(parents=True)
    for key,rows in tables.items():
        emit(out/(key+".csv"),rows)
    write_json(out/"audit.json",dict(schema="e002/bank-source-checked-v1",source=str(sample.run),
        manifest=sample.manifest_sha256,n=len(seen),arms=list(ARMS),stage=stage,queue=digest(queue),
        snapshot=digest(snapshot),checker=digest(__file__),scorer=digest(score.__file__),parent=AUDIT,
        shards=shards,counts=dict(counts),banks=len(refs),same_cells_different_selector=coincident,
        note="R2 selector throughout. c0 layer doses only on replay. Pools and KV checked against D6.7 hashes.",
        sha={f.name:digest(f) for f in out.glob("*.csv")}))
    print(dict(counts),len(coincident),"same-cell R1 checks")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--stage",required=True)
    parser.add_argument("--out",type=Path,required=True)
    run(**vars(parser.parse_args()))
