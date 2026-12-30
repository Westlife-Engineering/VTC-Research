"""CPU verification of J5 swaps. Only local tokenizers are loaded."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import torch

from . import inc_score as score, inc_source_swap as worker
from .cohort import Sample
from .config import AD_DIR, EOS, QWEN_DIR, YES, NO, digest, load_pilot
from .inc_order_check import validate_answer
from .inc_parent import emit
from .inc_relay import selected
from .inc_source_swap import CELLS, MODELS, require, read
from .lm import LM
from .runlog import tensor_digest, write_json


def verify_map(sample, allocation):
    order = sorted({p["product"] for p in sample.pairs},key=lambda g:hashlib.sha256(b"J5-"+g.encode()).hexdigest())
    seen = defaultdict(Counter)
    for p in sample.pairs:
        choices = allocation[p["pair_id"]]
        require(set(choices)==set(CELLS) and choices["r1"]==p["support"]["R1"]
                and choices["00"]==p["support"]["R2"],"diagonal")
        step = 1 if p["batch"]=="expand_1" else -1
        rows = {c:sample.support_rows[k] for c,k in choices.items()}
        require(rows["00"]["object_id"]==rows["01"]["object_id"] and
                rows["10"]["object_id"]==rows["11"]["object_id"], "camera changed support object")
        for c,r in rows.items():
            delta = (order.index(r["product"])-order.index(p["product"]))%18
            camera = (int(r["camera"][1:])-int(p["camera"][1:]))%5
            a,b = (0,0) if c=="r1" else map(int,c)
            require(r["label"]==("R1" if c=="r1" else "R2") and r["visibility"]=="normal"
                    and delta==a*step%18 and camera==b*step%5,"wrong source")
            seen[p["batch"],c][r["view_id"]]+=1
    require(len(seen)==10 and all(len(d)==90 and set(d.values())=={2} for d in seen.values()),"imbalance")


def tokenizer(model):
    from transformers import AutoTokenizer
    lm = object.__new__(LM)
    lm.tok = AutoTokenizer.from_pretrained(AD_DIR if model=="ad" else QWEN_DIR,local_files_only=True)
    lm.prefix = load_pilot()["qa"]["prefix"]
    lm.im_end = lm.tok.convert_tokens_to_ids("<|im_end|>")
    return lm


@lru_cache(maxsize=16)
def layout(lm,model,body):
    n = 676 if model=="ad" else 576
    ids = lm.ids_for(lm.template(body),[n,n])
    require(lm.layout(ids)==[(15,15+n),(17+n,17+2*n)],"template slots")
    spans = lm.text_spans(ids,body)
    text = ids.numel()-2*n
    inp = dict(rows_ref=576,rows_query=576,length=1152+text,text_tokens=text,
               stem_tokens=spans.stem.numel(),option_tokens=0,query_index="all")
    require(not spans.options.numel(),"binary options")
    # AD uses the full template before dropping both comparison spans.
    width = 100 if model=="ad" else 24
    def words(a,k):
        return torch.arange(a,a+k).repeat(3,1)
    i = torch.arange(576)
    xy = torch.stack((i*0,i//24,i%24))
    pos = torch.cat((words(0,15),15+xy,words(15+width,2),17+width+xy,words(17+2*width,text-17)),1)[:,None]
    return inp,tensor_digest(ids),tensor_digest(pos),int(pos.max())


def verify_decode(row,q,lm):
    validate_answer(row,q)
    z = score.join(row,q)
    a = row["answer"]
    eos = a["ids"][-1] in EOS
    require(a["text"]==lm.tok.decode(a["ids"],skip_special_tokens=True)
            and a["decode_first"]==(row["selection"]["endpoint"]+1 if a["steps"]>1 else None)
            and a["stop"]==("eos" if eos else "limit") and (eos or a["steps"]==q["max_new_tokens"])
            and not any(i in EOS for i in a["ids"][:-1]) and a["first_in_candidates"]==(z["first"] in (YES,NO)),
            "decode or stop")
    tokens,logits = a["top"]
    tied = {i for i,x in zip(tokens,logits,strict=True) if x==logits[0]}
    ranked = {tok:z["scores"][k] for tok,k in ((YES,"Yes"),(NO,"No")) if tok in tied}
    require(z["library"] in tied and (logits[-1]==logits[0] or z["library"]==min(tied))
            and z["tie"]==(len(ranked)>1)
            and z["first"]==(max(ranked,key=ranked.get) if z["tie"] else z["library"]), "BF16 tie")
    z["budget"] = (576,576)
    return z


def shard_info(sample,path):
    root = sample.run.parent
    stage = path.parent.name
    require(path.parents[1]==root/"work","shard root")
    split = path/"pairs.json"
    file = path/"provenance/source_swap.json"
    fp,meta = digest(file),read(file)
    model = meta["model"]
    cfg = root/f"config/{stage}.queue.json"
    queue = read(cfg)
    snap = root/f"provenance/{stage}/source.json"
    files = read(snap)["files"]
    job, = [j for j in queue["jobs"] if j["run"]==str(path)]
    latest = read(path/"logs/latest.json")
    end = json.loads((path/"logs/timing.jsonl").read_text().splitlines()[-1])
    cmd = ["e002.inc_source_swap","--source",str(sample.run),"--pairs",str(split),"--model",model]
    rows = path/"answers/source_swap.jsonl"
    batch = selected(sample,split)
    require(queue["stage"]==stage and queue["run"]==str(root) and queue["source_hash"]==digest(snap)
            and latest["argv"][-len(cmd):]==job["cmd"]==cmd and job["name"]==latest["name"]==path.name
            and latest["stage"]==stage and latest["passed"] and latest["code"]==0
            and meta==worker.metadata(sample,split,model) and all(files[k]==v for k,v in meta["files"].items())
            and len(batch)==job["n"] and job["pairs_sha256"]==meta["pairs_sha"]
            and job["data_sha256"]==sample.manifest_sha256 and end["event"]=="end" and end["status"]=="passed"
            and end["fingerprint"]==fp and end["notes"]["expected"]==10*len(batch)
            and end["notes"]["answers_sha"]==digest(rows),"shard provenance")
    return model,batch,rows,dict(meta=fp,sha256=digest(rows),queue=digest(cfg),source=digest(snap),
                                 pairs_sha=digest(split),rows=len(batch)*10,model=model)


def run(source,runs,out):
    sample = Sample(source.resolve(strict=True))
    out = out.resolve()
    require(not out.exists() and out.parent==sample.run.parent/"summary","unsafe output")
    donors = worker.allocation(sample.pairs)
    verify_map(sample,donors)
    pairs = {p["pair_id"]:p for p in sample.pairs}
    index,refs = worker.indexes(sample)
    questions = {q["question_id"]:q for q in sample.questions if q["kind"]=="binary"}
    parents = {m:worker.parents(sample,m,questions) for m in MODELS}
    lms = {m:tokenizer(m) for m in MODELS}
    raster = list(range(576))
    ih = tensor_digest(torch.arange(576))
    seen,shards,refpx,values = set(),{},{},{}
    preds = defaultdict(dict)
    counts = Counter()
    for folder in runs:
        model,batch,path,proof = shard_info(sample,folder.resolve(strict=True))
        ad = model=="ad"
        shards[str(path)] = proof
        lm,old = lms[model],parents[model]
        with path.open() as f:
            for i,p in enumerate(batch):
                pid = p["pair_id"]
                require((pid,model) not in seen,"duplicate pair")
                seen.add((pid,model))
                for _,item in sample.sides(p):
                    view = item["view_id"]
                    qid = view+"::binary"
                    q = questions[qid]
                    base = old["r1",qid][0]["selection"]
                    qhash = base["raw_hashes"][1] if ad else tensor_digest(worker.query(sample,p,item,index))
                    inp,ids,pos,end = layout(lm,model,q["body"])
                    embeddings = set()
                    for c in CELLS:
                        arm = model+"."+c
                        row = json.loads(next(f))
                        sel = row["selection"]
                        rid = donors[pid][c]
                        sup = "R1" if c=="r1" else "R2"
                        ref = sel["row_hashes"][0]
                        require(row["key"]==[arm,"base",qid] and row["status"]=="passed" and row["model"]==model
                                and row["variant"]=="base" and row["question_id"]==row["asked_id"]==qid
                                and row["arm"]==arm and row["fingerprint"]==proof["meta"] and row["seconds"]>=0
                                and row["test"]=="inc-source-swap" and row["diagnostic"]==(c in CELLS[2:])
                                and all(row[k]==q[k] for k in ("defect_code","small_batch")), "identity or order")
                        require(row["input"]==inp and sel["ref_anchors"]==sel["query_cells"]==raster
                                and sel["support_view_id"]==rid and row["support"]==sel["support"]==sup
                                and sel["template_sha256"]==ids and sel["pos_sha256"]==pos and sel["endpoint"]==end
                                and sel["comparison"]==("off" if ad else "absent")
                                and sel["row_hashes"]==[ref,ih,qhash,ih] and sel["query_pixels"]==index["R1",view]["pixels"]
                                and refpx.setdefault(rid,sel["ref_pixels"])==sel["ref_pixels"]
                                and values.setdefault((model,rid),ref)==ref and (ad or refs[rid]==ref),"physical inputs")
                        embeddings.add(sel["embeds_sha256"])
                        parent,source_key = old.get((c,qid),(None,None))
                        require(row["parent"]==source_key and row["replay"]==(parent is not None and i==0),"replay")
                        if parent is not None:
                            worker.endpoint(model,parent,sel)
                            require(all(parent[k]==row[k] for k in ("answer","scores","input","margin")),"parent answer")
                        if parent is not None and i:
                            require(row["reused_from"]==parent["key"] and row["seconds"]==0,"reuse")
                            counts["reused"]+=1
                        else:
                            require("reused_from" not in row,"generation")
                            counts["replays" if row["replay"] else "new"]+=1
                        preds[arm][qid] = verify_decode(row,q,lm)
                    require(len(embeddings)==5,"inert swap")
            require(not f.read().strip(),"extra rows")
    require(len(seen)==720 and len(set(refpx.values()))==180 and len(set(values.values()))==360
            and counts["new"]==5040 and counts["reused"]+counts["replays"]==2160,"coverage")
    tables = defaultdict(list)
    cases = {}
    for arm,answers in sorted(preds.items()):
        require(answers.keys()==questions.keys(),"question coverage")
        main,cases[arm],products = score.metrics(arm,answers,pairs,sample.items,{})
        for pid,d in cases[arm].items():
            d.update(batch=pairs[pid]["batch"],donor=donors[pid][arm.split(".")[1]])
        tables["main"].append(main)
        tables["product"].extend(products)
        tables["cases"].extend(cases[arm].values())
    for a in cases:
        for b in cases:
            if a!=b and a.split(".")[0]==b.split(".")[0]:
                tables["flips"].extend(dict(reference=a,arm=b,**z) for z in score.compare(cases[a],cases[b]))
    out.mkdir(parents=True,exist_ok=False)
    for name,data in tables.items():
        emit(out/(name+".csv"),data)
    write_json(out/"audit.json",dict(n=len(pairs),manifest=sample.manifest_sha256,source=str(sample.run),
        counts=dict(counts),arms=list(cases),shards=shards,parents=worker.PARENTS,cache=worker.CACHE,
        sha={f.name:digest(f) for f in out.glob("*.csv")},checker=digest(__file__),scorer=digest(score.__file__),
        note="Both batches pooled for inc_score thresholds. AD row hashes are attested, not recomputed."))
    print(out,dict(counts))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--runs",type=Path,nargs="+",required=True)
    parser.add_argument("--out",type=Path,required=True)
    run(**vars(parser.parse_args()))
