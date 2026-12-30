"""Verify L6 sharded responses on CPU before publishing matched score tables.

Rebuild AD template, positions and selection independently. Check the original
H24 cells and question identities against accepted native R1 answers. Input
values are attested by GPU hashes and identity tests, not regenerated on CPU.
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path

import torch

from . import inc_ablate as worker, inc_score as score
from .cohort import Sample
from .config import AD_DIR, EOS, digest, hkey, load_pilot
from .inc_order_check import validate_answer
from .inc_parent import emit
from .inc_relay import selected
from .lm import LM
from .main_table import candidates
from .runlog import tensor_digest, write_json


def read(path):
    return json.loads(path.read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def original(sample, questions):
    path = sample.run.parent/"summary/x1/audit.json"
    audit = read(path)
    require(audit["source"]==str(sample.run) and audit["manifest"]==sample.manifest_sha256
            and audit["waves"]==["fresh01a","fresh01b"],"native audit")
    found = {}
    for filename,meta in audit["shards"].items():
        path0 = Path(filename)
        require(path0.parents[2].name in audit["waves"] and path0.parents[3]==sample.run.parent/"work"
                and digest(path0)==meta["sha256"],"native answers changed")
        with path0.open() as f:
            for line in f:
                row = json.loads(line)
                qid = row["question_id"]
                if row["arm"]!="late24.avg64" or qid not in questions:
                    continue
                require(qid not in found and row["key"]==["late24.avg64","base",qid]
                        and row["support"]=="R1" and row["variant"]=="base","native key")
                score.join(row,questions[qid])
                found[qid] = row["selection"]
    require(found.keys()==questions.keys(),"missing native H24 counterpart")
    return found,digest(path)


def tokenizer():
    from transformers import AutoTokenizer
    lm = object.__new__(LM)
    lm.tok = AutoTokenizer.from_pretrained(AD_DIR,local_files_only=True)
    lm.prefix = load_pilot()["qa"]["prefix"]
    lm.im_end = lm.tok.convert_tokens_to_ids("<|im_end|>")
    return lm


@lru_cache(maxsize=1024)
def template(lm,body):
    ids = lm.ids_for(lm.template(body),[676,676])
    require(lm.layout(ids)==[(15,691),(693,1369)],"AD delimiters")
    spans = lm.text_spans(ids,body)
    return tensor_digest(ids),ids.numel()-1352,len(spans.stem),len(spans.options)


def positions(ri,qi,text):
    # The released comparison coordinates overlap raw 0,0 through 23,23.
    # Neither truncation nor masking changes the position of any text token.
    def visual(start,idx):
        rows = torch.tensor(idx)
        h = torch.where(rows<576,rows//24,rows-576)
        w = torch.where(rows<576,rows%24,rows-576)
        return start+torch.stack([torch.zeros_like(rows),h,w])

    def words(start,n):
        return torch.arange(start,start+n).repeat(3,1)

    return torch.cat([words(0,15),visual(15,ri),words(115,2),visual(117,qi),words(217,text-17)],1)[:,None]


def selectors(scores, ref_seed, query_seed):
    def retained(seed):
        order = sorted(range(576),key=lambda i:hkey(42,"e002-control",[seed,"L6",str(i)]))
        return sorted(order[100:])
    vals = scores.float().tolist()
    require(len(vals)==576 and all(map(math.isfinite,vals)),"cached H24 scores")
    cells = sorted(sorted(range(576),key=lambda i:(-vals[i],i))[:24])
    anchors = [24*y+x for y in range(0,24,3) for x in range(0,24,3)]
    all_rows = list(range(576))
    return dict(h24=(anchors,cells),full=(all_rows,all_rows),random=(retained(ref_seed),retained(query_seed)))


def verify_inputs(row,lm,q,expected,info,parent):
    sel = row["selection"]
    raw,cmp = worker.ARMS[row["arm"]]
    ri,qi = expected[raw]
    require((sel["raw"],sel["comparison"])==(raw,cmp) and sel["ref_anchors"]==ri and sel["query_cells"]==qi
            and all(sel[k]==v for k,v in info.items()) and parent["query_cells"]==expected["h24"][1]
            and parent["ref_anchors"]==expected["h24"][0] and all(parent[k]==info[k] for k in
                ("source","source_hash","support_view_id","support")),"support or selected physical cells")
    extra = [] if cmp=="off" else list(range(576,676))
    ri,qi = ri+extra,qi+extra
    ids,text,stem,opts = template(lm,q["body"])
    pos = positions(ri,qi,text)
    input_meta = dict(rows_ref=len(ri),rows_query=len(qi),length=text+len(ri)+len(qi),text_tokens=text,
                      stem_tokens=stem,option_tokens=opts,query_index="all" if len(qi)>=576 else [693+i for i in qi])
    require(row["input"]==input_meta and sel["template_sha256"]==ids and sel["pos_sha256"]==tensor_digest(pos)
            and sel["endpoint"]==int(pos.max())==text+199,"coordinate, template or endpoint")
    return len(ri),len(qi)


def verify_answer(row,lm,q):
    require(row["key"]==[row["arm"],"base",q["question_id"]] and row["variant"]=="base" and row["support"]=="R1"
            and row["test"]=="inc-ablate" and row["question_id"]==row["asked_id"]==q["question_id"]
            and all(row[k]==q[k] for k in ("small_batch","defect_code"))
            and "reused_from" not in row and row["seconds"]>=0,"answer identity")
    validate_answer(row,q)
    z = score.join(row,q)
    a = row["answer"]
    end = a["ids"][-1] in EOS
    require(a["text"]==lm.tok.decode(a["ids"],skip_special_tokens=True)
            and a["decode_first"]==(row["selection"]["endpoint"]+1 if a["steps"]>1 else None)
            and a["stop"]==("eos" if end else "limit") and (end or a["steps"]==q["max_new_tokens"])
            and not any(i in EOS for i in a["ids"][:-1]) and a["first_in_candidates"]==(z["first"] in candidates(q)),
            "decode text, stop, positions or candidate")
    tokens,logits = a["top"]
    tied = {t for t,l in zip(tokens,logits) if l==logits[0]}
    if logits[-1] < logits[0]:
        keys = ["Yes","No"] if q["kind"]=="binary" else list(q["options"])
        ranked = {t:z["scores"][k] for t,k in zip(candidates(q),keys) if t in tied}
        require(z["library"]==min(tied) and z["tie"]==(len(ranked)>1)
                and z["first"]==(max(ranked,key=ranked.get) if z["tie"] else z["library"]),"BF16 tie handling")
    return z


def verify_group(group):
    """The same two raw streams must underlie every comparison intervention."""
    require(set(group)==set(worker.ARMS),"incomplete question")
    require(len({s["embeds_sha256"] for s in group.values()})==len(group),"identical interventions")
    cr,cq = group["ad-paired"]["comparison_hashes"]
    require(cr!=cq and cr and cq,"inert comparison")
    for arm,(mode,cmp) in worker.ARMS.items():
        base = {"h24":"ad-h24-nocmp","full":"ad-nocmp","random":"ad-rand100"}[mode]
        s = group[arm]
        require(s["raw_hashes"]==group[base]["raw_hashes"] and s["comparison_hashes"]==
                {"off":[None,None],"ref":[cr,cr],"qry":[cr,cq]}[cmp],"raw or comparison content")
    require(len({s["pos_sha256"] for s in group.values()})==5,"positions")
    for prefix in ("ad-","ad-h24-"):
        require(group[prefix+"paired"]["pos_sha256"]==group[prefix+"refcmp"]["pos_sha256"],"replacement position")


def verify_shard(shard,sample):
    root = sample.run.parent
    wave = shard.parent.name
    queue = root/f"config/{wave}.queue.json"
    snap = root/f"provenance/{wave}/source.json"
    cfg = read(queue)
    require(shard.parent.parent==root/"work" and cfg["stage"]==wave and cfg["run"]==str(root)
            and cfg["source_hash"]==digest(snap),"queue")
    job, = [j for j in cfg["jobs"] if j["run"]==str(shard)]
    latest = read(shard/"logs/latest.json")
    end = json.loads((shard/"logs/timing.jsonl").read_text().splitlines()[-1])
    path = shard/"answers/ablate.jsonl"
    proof = shard/"acceptance/identity.json"
    pairfile = shard/"pairs.json"
    cmd = ["e002.inc_ablate","--source",str(sample.run),"--pairs",str(pairfile)]
    meta_path = shard/"provenance/ablate.json"
    fp,m = digest(meta_path),read(meta_path)
    ids = read(pairfile)
    files = read(snap)["files"]
    require(latest["passed"] and latest["code"]==0 and latest["stage"]==wave
            and latest["name"]==job["name"]==shard.name and latest["argv"][-len(cmd):]==cmd==job["cmd"]
            and m==worker.metadata(sample,pairfile) and all(files[k]==v for k,v in m["source_files"].items())
            and m["manifest"]==job["data_sha256"] and m["pairs_sha"]==job["pairs_sha256"]
            and len(set(ids))==len(ids)==job["n"] and end["event"]=="end" and end["status"]=="passed"
            and end["fingerprint"]==fp and end["notes"]["answers_sha"]==digest(path)
            and end["notes"]["identity"]==digest(proof),"shard provenance")
    return ids,fp,read(proof),dict(source=digest(snap),queue=digest(queue),meta=fp,pairs_sha=digest(pairfile),
                                  rows=end["notes"]["expected"],sha256=end["notes"]["answers_sha"],proof=digest(proof))


def run(args):
    sample = Sample(args.source.resolve(strict=True))
    pairs = {p["pair_id"]:p for p in selected(sample,args.pairs)}
    questions = {q["question_id"]:q for q in sample.questions if q["pair_id"] in pairs}
    out = args.out.resolve()
    require(not out.exists() and not any(out.is_relative_to(sample.run.parent/name)
            for name in ("dataset","cache","work","config","provenance")),"unsafe output")
    parent,parent_sha = original(sample,questions)
    lm = tokenizer()
    preds,geo,groups = defaultdict(dict),defaultdict(dict),defaultdict(dict)
    shards,refs,visual = {},{},{}
    missing = set(pairs)
    for shard in args.runs:
        shard = shard.resolve(strict=True)
        ids,fp,proof,attest = verify_shard(shard,sample)
        require(set(ids)<=missing,"extra or duplicate pairs")
        missing.difference_update(ids)
        path = shard/"answers/ablate.jsonl"
        shards[str(path)] = attest
        expected = [(arm,"base",q["question_id"]) for pid in ids for _,item in sample.sides(pairs[pid])
                    for q in sample.questions_of(item["view_id"]) for arm in worker.ARMS]
        first = pairs[ids[0]]["normal"]["view_id"]+"::binary"
        require(len(expected)==attest["rows"] and proof["key"]==["ad-paired","base",first]
                and proof["stock"]==proof["packed"],"identity logits or count")
        data = {}
        with path.open() as f:
            for key,line in zip(expected,f,strict=True):
                row = json.loads(line)
                a,_,qid = key
                require(tuple(row["key"])==key and row["fingerprint"]==fp,"key, order or fingerprint")
                q = questions[qid]
                view = q["view_id"]
                ref = pairs[q["pair_id"]]["support"]["R1"]
                if view not in data:
                    item = sample.items[view]
                    scores,info = worker.read_cache(sample,ref,item)
                    data[view] = selectors(scores,sample.support_rows[ref]["resized_sha256"],item["resized_sha256"]),info
                sel = row["selection"]
                z = verify_answer(row,lm,q)
                z["budget"] = verify_inputs(row,lm,q,*data[view],parent[qid])
                require(refs.setdefault(ref,sel["ref_pixels"])==sel["ref_pixels"],"support pixels changed")
                hashes = (sel["raw_hashes"],sel["comparison_hashes"])
                require(visual.setdefault((a,view),hashes)==hashes,"visual content changed across questions")
                if list(key)==proof["key"]:
                    require(proof["scores"]==row["scores"] and proof["answer"]==row["answer"],"identity generation")
                preds[a][qid] = z
                geo[a][view] = sel["query_cells"]
                groups[qid][a] = sel
    require(not missing and groups.keys()==questions.keys(),"incomplete coverage")
    for group in groups.values():
        verify_group(group)
    results,reports,products,flips = {},[],[],[]
    for a in worker.ARMS:
        row,results[a],p = score.metrics(a,preds[a],pairs,sample.items,geo[a])
        reports.append(row)
        products.extend(p)
    for a in worker.ARMS:
        for b in worker.ARMS:
            if a!=b:
                flips.extend(dict(reference=a,arm=b,**r) for r in score.compare(results[a],results[b]))
    out.mkdir(parents=True,exist_ok=False)
    for name,rows in (("main",reports),("product",products),("cases",[x for r in results.values() for x in r.values()]),
                      ("flips",flips)):
        emit(out/(name+".csv"),rows)
    write_json(out/"audit.json",dict(source=str(sample.run),manifest=sample.manifest_sha256,cohort=digest(args.pairs),
               n=len(pairs),questions=len(questions),native_h24_audit=parent_sha,arms=list(worker.ARMS),shards=shards,
               scorer=digest(score.__file__),checker=digest(__file__),sha={p.name:digest(p) for p in out.glob("*.csv")},
               coverage="raw query cells only; retained comparison rows still derive from full AD inputs"))
    print(out,len(pairs),"pairs",len(questions),"questions",len(worker.ARMS),"arms")


if __name__=="__main__":
    run(worker.arguments(check=True))
