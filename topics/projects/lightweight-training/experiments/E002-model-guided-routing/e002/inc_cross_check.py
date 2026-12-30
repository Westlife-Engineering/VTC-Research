"""CPU audit of J1. Rebuild H24 cells, hash both sources and reconstruct all M-RoPE coordinates."""
from __future__ import annotations

import json
import math

import torch

from . import inc_cross as j, inc_cross_stats as stats
from .cohort import Sample
from .config import digest, load_pilot, QWEN_DIR
from .inc_cross import BUDGETS, CELLS, SUPPORTS, require, read, name
from .inc_order_check import validate_answer
from .inc_relay import selected
from .inc_score import join
from .lm import LM
from .runlog import tensor_digest, write_json


def positions(cells, budget, length):
    def text(start,n):
        return torch.arange(start,start+n).repeat(3,1)

    def image(start,v):
        return start+torch.stack((torch.zeros_like(v),v//24,v%24))

    stride = {16:6,64:3}[budget]
    anchors = torch.arange(576).reshape(24,24)[::stride,::stride].flatten()
    tail = length-17-budget-24
    pos = torch.cat((text(0,15),image(15,anchors),text(39,2),image(41,cells),text(65,tail)),1)
    return anchors,pos[:,None]


def template(lm,q):
    ids = lm.ids_for(lm.template(q["body"]),[576,576])
    spans = lm.text_spans(ids,q["body"])
    require(lm.layout(ids)==[(15,591),(593,1169)] and not spans.options.numel(),"binary layout")
    return tensor_digest(ids),ids.numel()-1152,spans.stem.numel()


def verify_origin(sel,cache,info,b,q,signature,inp):
    scores = cache["dev"][cache["taps"].index(24)].float().tolist()
    require(len(scores)==576 and all(math.isfinite(x) for x in scores),"H24 scores")
    rank = sorted(range(576),key=lambda i:(-scores[i],i))
    cells = torch.tensor(sorted(rank[:24]))
    template_hash,text,stem = signature
    n = BUDGETS[b]
    length = n+24+text
    anchors,pos = positions(cells,n,length)
    require(inp==dict(rows_ref=n,rows_query=24,length=length,text_tokens=text,stem_tokens=stem,
                      option_tokens=0,query_index=(593+cells).tolist()),"physical row counts/indices")
    require(sel["template_sha256"]==template_hash and sel["pos_sha256"]==tensor_digest(pos)
            and sel["support"]==cache["support"] and sel["support_view_id"]==info["support_view_id"]
            and sel["source"]==info["source"] and sel["source_hash"]==info["source_hash"]
            and sel["query_cells"]==cells.tolist() and sel["ref_anchors"]==anchors.tolist()
            and sel["query_mode"]=="late24" and sel["ref_mode"]==b.split(".")[1]
            and sel["reference"]==({"source":"pool"} if n==16 else {"source":"pool","grid":[8,8]})
            and sel["expression"] is None and cache["view_id"]==q["view_id"]
            and sel["row_hashes"][1:]==[tensor_digest(r) for r in (anchors,cache["z"][cells],cells)],
            "rank, positions, source or row hashes")


def verify_row(row,original,question,b,c,info,first,lm):
    s,r = "R"+c[0],"R"+c[1]
    qid = question["question_id"]
    a,ref = original[s,b,qid],original[r,b,qid]
    arm = name(b,c)
    require(row["key"]==[arm,"base",qid] and row["arm"]==arm and row["variant"]=="base"
            and row["test"]=="inc-cross" and row["support"]==row["read_support"]==r
            and row["selection_support"]==s and row["diagnostic"]==(s!=r)
            and row["caches"]==info and row["parent_keys"]==[a["key"],ref["key"]]
            and row["input"]==a["input"] and row["asked_id"]==row["question_id"]==qid
            and all(row[k]==question[k] for k in ("small_batch","defect_code")), "cross provenance")
    target = dict(a["selection"])
    source = ref["selection"]
    for field in ("support","support_view_id","reference","reference_stats","ref_anchors"):
        target[field] = source[field]
    target["row_hashes"] = source["row_hashes"][:2]+target["row_hashes"][2:]
    require(row["selection"]==target,"crossed row selection or position")
    z = join(row,question)
    validate_answer(row,question)
    answer = row["answer"]
    require(answer["text"]==lm.tok.decode(answer["ids"],skip_special_tokens=True)
            and answer["decode_first"]==(65+row["input"]["text_tokens"]-17 if answer["steps"]>1 else None),
            "decode text or position")
    require(row["replay"]==(s==r and first),"missing first replay")
    if s==r:
        require(row["answer"]==a["answer"] and row["scores"]==a["scores"] and row["margin"]==a["margin"],
                "diagonal answer changed")
    if s==r and not first:
        require(row["reused_from"]==a["key"] and row["seconds"]==0,"reuse provenance")
    else:
        require("reused_from" not in row and row["seconds"]>=0,"must generate")
    z["cells"] = target["query_cells"]
    return z


def validate_queue(shard,sample,meta):
    stage = shard.parent.name
    root = sample.run.parent
    path = root/f"config/{stage}.queue.json"
    if not path.exists():
        return None
    queue = read(path)
    snapshot = root/f"provenance/{stage}/source.json"
    require(queue["run"]==str(root) and queue["stage"]==stage and digest(snapshot)==queue["source_hash"],
            "cross queue")
    job, = [t for t in queue["jobs"] if t["run"]==str(shard)]
    latest = read(shard/"logs/latest.json")
    cmd = ["e002.inc_cross","--source",str(sample.run),"--pairs",str(shard/"pairs.json")]
    require(job["cmd"]==latest["argv"][-len(cmd):]==cmd and latest["passed"] and latest["code"]==0
            and latest["stage"]==stage and latest["name"]==job["name"]==shard.name
            and job["n"]==len(meta["pairs"]) and job["pairs_sha256"]==meta["pairs_sha"]
            and job["data_sha256"]==sample.manifest_sha256,"cross command")
    files = read(snapshot)["files"]
    require(all(files[k]==v for k,v in meta["source_files"].items()),"snapshot changed")
    return dict(queue=digest(path),source=digest(snapshot))


def run(args):
    from transformers import AutoTokenizer
    sample = Sample(args.source.resolve(strict=True))
    pairs = selected(sample,args.pairs)
    lookup = {p["pair_id"]:p for p in pairs}
    require(not args.output.exists() and not args.output.resolve().is_relative_to(sample.run)
            and not args.output.resolve().is_relative_to(sample.run.parent/"cache"),"unsafe destination")
    originals,files = j.parents(sample,set(lookup),choices=True)
    parent = {}
    questions = sample.by_question
    for key,row in originals.items():
        q = questions[key[-1]]
        validate_answer(row,q)
        parent[key]=join(row,q)
    lm = object.__new__(LM)
    lm.tok = AutoTokenizer.from_pretrained(QWEN_DIR,local_files_only=True)
    lm.prefix = load_pilot()["qa"]["prefix"]
    lm.im_end = lm.tok.convert_tokens_to_ids("<|im_end|>")
    binary,seen,shards,supports = {},set(),[],{}
    for shard in args.runs:
        shard = shard.resolve(strict=True)
        path = shard/"provenance/cross.json"
        meta,fp = read(path),digest(path)
        ids=meta["pairs"]
        require(ids and len(ids)==len(set(ids)) and set(ids)<=lookup.keys() and not seen.intersection(ids),"shard IDs")
        seen.update(ids)
        split = shard/"pairs.json" if (shard/"pairs.json").exists() else args.pairs
        subset = {p:d for p,d in files.items() if set(read(j.Path(p)/"pairs.json")).intersection(ids)}
        m = j.metadata(sample,ids,subset,digest(split))
        queue = validate_queue(shard,sample,meta)
        if queue:
            # Snapshot pins helper versions even if a later wave has extended a route.
            require(meta["source_files"].keys()==m["source_files"].keys(),"source set")
            m["source_files"] = meta["source_files"]
        require(read(split)==ids and m==meta,"cross shard metadata")
        end = json.loads((shard/"logs/timing.jsonl").read_text().splitlines()[-1])
        answers = shard/"answers/cross.jsonl"
        require(end["status"]=="passed" and end["event"]=="end" and end["fingerprint"]==fp
                and end["notes"]["expected"]==16*len(ids) and end["notes"]["answers_sha"]==digest(answers),
                "unverified stage")
        records = {}
        with answers.open() as stream:
            for line in stream:
                row = json.loads(line)
                key = tuple(row["key"])
                require(row["fingerprint"]==fp and row["status"]=="passed" and key not in records,"stale/duplicate")
                records[key]=row
        for i,pid in enumerate(ids):
            pair = lookup[pid]
            for role,item in sample.sides(pair):
                q, = [q for q in sample.questions_of(item["view_id"]) if q["kind"]=="binary"]
                qid = q["question_id"]
                data,info = j.cache_data(sample,pair,item,"cpu")
                signature = template(lm,q)
                for b in BUDGETS:
                    for sup in SUPPORTS:
                        row = originals[sup,b,qid]
                        sel = row["selection"]
                        verify_origin(sel,data[sup],info[sup],b,q,signature,row["input"])
                        identity = (b,pair["support"][sup])
                        ref = (info[sup]["ref_z"],sel["row_hashes"][0])
                        require(supports.setdefault(identity,ref)==ref,"inconsistent support hash")
                        for choice in ("type","location"):
                            other = originals.get((sup,b,item["view_id"]+"::"+choice))
                            if other:
                                require(all(other["selection"][k]==sel[k] for k in sel
                                            if k not in ("pos_sha256","template_sha256")), "choice route changed")
                    for c in CELLS:
                        row = records.pop((name(b,c),"base",qid))
                        binary[b,c,qid] = verify_row(row,originals,q,b,c,info,i==0 and role=="normal",lm)
        require(not records,"unexpected records")
        shards.append(dict(shard=str(shard),n=len(ids),answer_sha=end["notes"]["answers_sha"],
                           metadata_sha=fp,queue=queue))
    require(seen==set(lookup),"missing pairs")
    fixed = stats.parent_cuts(args.frozen,pairs)
    result = dict(pairs=len(lookup),pairs_sha=digest(args.pairs),binary_records=len(binary),shards=shards,
                  parents=files,frozen=digest(args.frozen) if args.frozen else None,
                  script=digest(__file__),statistics=digest(stats.__file__),budgets={},
                  notes=["Selection first, reference second. Only 11 and 22 are candidate systems.",
                         "Compatibility = (11 + 22 - 12 - 21)/2. Main effects average the two support changes.",
                         "Thresholds are held out by product within batch. Parent thresholds come from R1.",
                         "Only binary changed for crossed cells. Fixed choice combinations are diagnostic.",
                         "Cluster intervals use 5000 product draws with thresholds fixed, seed 942.",
                         "Reference z verified at execution. CPU verifies cache, original pooled hashes and consistency."])
    for b in BUDGETS:
        cases = stats.make_cases(pairs,b,binary,parent)
        cuts = stats.calibrate(cases,fixed.get(b))
        result["budgets"][b] = dict(cuts=cuts,groups=stats.stratified(cases),clusters=stats.clusters(cases),
                                     cases=cases)
    write_json(args.output,result)


if __name__=="__main__":
    run(j.arguments(check=True))
