"""CPU L7 acceptance, matched four-cell comparisons and joint nonadditivity.

Only question-level endpoint replays go through the language model in the worker.
The checker verifies the pinned L6 answers and reconstructs the positions of all
eight arms. Input values are attested by worker hashes, not regenerated here.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median

from . import inc_ablate as l6, inc_ablate_check as check, inc_score as score, inc_slot as worker
from .cohort import Sample
from .config import digest
from .inc_parent import emit
from .inc_relay import selected
from .inc_slot import require
from .runlog import tensor_digest, write_json


def verify_shard(shard,sample,old):
    root = sample.run.parent
    wave = shard.parent.name
    queue = root/f"config/{wave}.queue.json"
    snap = root/"provenance"/wave/"source.json"
    cfg = check.read(queue)
    require(shard.parent.parent==root/"work" and cfg["run"]==str(root) and cfg["stage"]==wave
            and cfg["source_hash"]==digest(snap), "queue source")
    job, = [j for j in cfg["jobs"] if j["run"]==str(shard)]
    latest = check.read(shard/"logs/latest.json")
    end = json.loads((shard/"logs/timing.jsonl").read_text().splitlines()[-1])
    path = shard/"answers/slot.jsonl"
    proof = shard/"acceptance/identity.json"
    pairfile = shard/"pairs.json"
    cmd = ["e002.inc_slot","--source",str(sample.run),"--pairs",str(pairfile)]
    meta = shard/"provenance/slot.json"
    m,fp = check.read(meta),digest(meta)
    files = check.read(snap)["files"]
    ids = check.read(pairfile)
    require(latest["passed"] and latest["code"]==0 and latest["stage"]==wave
            and latest["name"]==job["name"]==shard.name and latest["argv"][-len(cmd):]==cmd==job["cmd"]
            and m==worker.metadata(sample,pairfile) and all(files[k]==v for k,v in m["source_files"].items())
            and job["data_sha256"]==m["manifest"] and job["pairs_sha256"]==m["pairs_sha"]
            and len(ids)==len(set(ids))==job["n"]>0 and end["event"]=="end" and end["status"]=="passed"
            and end["fingerprint"]==fp and digest(path)==end["notes"]["answers_sha"]
            and digest(proof)==end["notes"]["identity"] and end["counts"]["replays"]==4,
            "run provenance or shard identity")
    qid, = [q["question_id"] for q in sample.by_pair[ids[0]] if q["role"]=="normal" and q["kind"]=="binary"]
    checks = check.read(proof)
    require(set(checks)==set(worker.OLD), "missing endpoint witnesses")
    for a in worker.OLD:
        r = old[a,qid]
        require(checks[a]==dict(question=qid,embeds=r["selection"]["embeds_sha256"],
                pos=r["selection"]["pos_sha256"],answer=r["answer"],scores=r["scores"]), "endpoint replay")
    attest = dict(queue=digest(queue),source=digest(snap),meta=fp,proof=digest(proof),sha256=digest(path),
                  pairs_sha=digest(pairfile),rows=end["notes"]["expected"])
    return ids,fp,path,attest


def verify_inputs(a,row,template,expected,info,group):
    """Cross-check new hashes to both frozen endpoints and rebuild the two asymmetric layouts."""
    mode,bits = worker.DESIGN[a]
    here = row["selection"]
    prefix = worker.PREFIX[mode]
    off,on = (group[prefix+k]["selection"] for k in ("nocmp","refcmp"))
    cr = group["ad-refcmp"]["selection"]["comparison_hashes"][0]
    ri,qi = expected[mode]
    cmp = {"00":"off","11":"ref"}.get(bits,bits)
    require(cr and on["comparison_hashes"]==[cr,cr] and here["raw"]==mode and here["comparison"]==cmp
            and here["comparison_hashes"]==[cr if b=="1" else None for b in bits]
            and off["raw_hashes"]==here["raw_hashes"]==on["raw_hashes"]
            and here["ref_anchors"]==ri and here["query_cells"]==qi
            and all(here[k]==v for k,v in info.items()), "comparison or raw source")
    extra = list(range(576,676))
    ri = ri+(extra if bits[0]=="1" else [])
    qi = qi+(extra if bits[1]=="1" else [])
    ids,text,stem,opts = template
    pos = check.positions(ri,qi,text)
    expected_input = dict(rows_ref=len(ri),rows_query=len(qi),length=text+len(ri)+len(qi),text_tokens=text,
                          stem_tokens=stem,option_tokens=opts,query_index="all" if len(qi)>=576 else [693+i for i in qi])
    require(row["input"]==expected_input and here["template_sha256"]==ids and here["pos_sha256"]==tensor_digest(pos)
            and here["endpoint"]==int(pos.max())==text+199, "slot coordinates, row counts or text endpoint")
    return len(ri),len(qi)


def verify_group(group):
    require(set(group)==set(worker.DESIGN), "incomplete design")
    for field in ("embeds_sha256","pos_sha256"):
        require(len({r["selection"][field] for r in group.values()})==8, "inactive intervention")
    for prefix in worker.PREFIX.values():
        a,b,c,d = [group[prefix+x]["input"]["length"] for x in ("nocmp","slot10","slot01","refcmp")]
        require(a+100==b==c==d-100, "comparison dose")


def contrast(off,ref,qry,both):
    return {"01-10":qry-ref, "10-00":ref-off, "01-00":qry-off, "11-10":both-ref, "11-01":both-qry,
            "ref_average":((ref-off)+(both-qry))/2, "query_average":((qry-off)+(both-ref))/2,
            "11-10-01+00":both-ref-qry+off}


def effects(results,batches):
    """Compute within-pair contrasts before aggregating. Omit unavailable location questions."""
    cols = ("D","C","v","n","rank","both_binary","N_binary","V_binary","N_type","V_type",
            "N_location","V_location","N_type_gate","V_type_gate","N_location_gate","V_location_gate",
            "type_E","location_E","type_rank1","location_rank1","type_beats_normal","location_beats_normal")
    rows = []
    for mode,prefix in worker.PREFIX.items():
        cells = [results[prefix+k] for k in ("nocmp","slot10","slot01","refcmp")]
        for batch in ("all","expand_1","expand_2"):
            pids = [pid for pid,b in batches.items() if batch=="all" or b==batch]
            for metric in cols:
                values = defaultdict(list)
                for pid in pids:
                    covered = [metric in cell[pid] for cell in cells]
                    require(all(covered) or not any(covered), "mismatched metric coverage")
                    if all(covered):
                        for name,value in contrast(*(cell[pid][metric] for cell in cells)).items():
                            values[name].append(value)
                for name,x in values.items():
                    rows.append(dict(raw=mode,batch=batch,metric=metric,contrast=name,n=len(x),mean=mean(x),
                                     median=median(x),positive=sum(v>0 for v in x),negative=sum(v<0 for v in x)))
    return rows


def run(args):
    sample = Sample(args.source.resolve(strict=True))
    root = sample.run.parent
    doc = worker.audit(sample)
    out = args.out.resolve()
    require(out.parent==root/"summary" and not out.exists(), "new X summary folder required")
    require(digest(args.pairs)==doc["cohort"] and digest(check.__file__)==doc["checker"]
            and digest(score.__file__)==doc["scorer"], "cohort or L6 verification changed")
    pairs = {p["pair_id"]:p for p in selected(sample,args.pairs)}
    require(len(pairs)==360, "full X required")
    batches,splits = {},{}
    for name in ("expand_1","expand_2"):
        path = root/"config"/(name+".json")
        ids = check.read(path)
        require(len(set(ids))==len(ids)==180 and not batches.keys() & set(ids), "batch overlap or size")
        batches.update(dict.fromkeys(ids,name))
        splits[name] = digest(path)
    require(batches.keys()==pairs.keys(), "batch coverage")
    old = worker.endpoints(doc,list(pairs.values()),sample)
    lm = check.tokenizer()
    missing = set(pairs)
    preds,geo = defaultdict(dict),defaultdict(dict)
    shards,refs = {},{}
    for shard in args.runs:
        ids,fp,path,attest = verify_shard(shard.resolve(strict=True),sample,old)
        require(set(ids)<=missing, "duplicate or foreign pair")
        missing.difference_update(ids)
        shards[str(path)] = attest
        count = 0
        with path.open() as f:
            for pid in ids:
                ref = pairs[pid]["support"]["R1"]
                for _,item in sample.sides(pairs[pid]):
                    view = item["view_id"]
                    info0 = None
                    for q in sample.questions_of(view):
                        qid = q["question_id"]
                        group = {a:old[a,qid] for a in worker.OLD}
                        for a in worker.NEW:
                            row = json.loads(next(f))
                            require(row["key"]==[a,"base",qid] and row["arm"]==a and row["test"]=="inc-slot"
                                    and row["fingerprint"]==fp and row["status"]=="passed", "shard order or key")
                            count += 1
                            group[a] = row
                        verify_group(group)
                        parent = group["ad-h24-nocmp"]["selection"]
                        info = {k:parent[k] for k in ("ref_pixels","query_pixels","source","source_hash",
                                                     "support_view_id","support")}
                        if info0 is None:
                            info0 = info
                            require(info["support_view_id"]==ref and info["support"]=="R1", "R1 identity")
                            cr = group["ad-refcmp"]["selection"]["comparison_hashes"][0]
                            require(refs.setdefault(ref,cr)==cr, "R1 comparison not constant across queries")
                            expected = {"h24":(parent["ref_anchors"],parent["query_cells"]),
                                        "full":(list(range(576)),list(range(576)))}
                        require(info==info0, "changed support or query")
                        template = check.template(lm,q["body"])
                        for a,row in group.items():
                            require(row["test"]==("inc-slot" if a in worker.NEW else "inc-ablate"), "record source")
                            # The L6 scorer expects its original stage name. All answer fields are unchanged.
                            z = check.verify_answer(dict(row,test="inc-ablate"),lm,q)
                            z["budget"] = verify_inputs(a,row,template,expected,info,group)
                            require(qid not in preds[a], "duplicate question")
                            preds[a][qid] = z
                            geo[a][view] = row["selection"]["query_cells"]
            require(not f.readline() and count==attest["rows"], "row count")
    require(not missing and len(preds)==8 and all(len(p)==2128 for p in preds.values()), "coverage")
    results,reports,products,flips = {},[],[],[]
    for a in worker.DESIGN:
        row,results[a],p = score.metrics(a,preds[a],pairs,sample.items,geo[a])
        reports.append(row)
        products.extend(p)
    for a,(mode,_) in worker.DESIGN.items():
        for b,(other,_) in worker.DESIGN.items():
            if a!=b and mode==other:
                flips.extend(dict(reference=a,arm=b,**r) for r in score.compare(results[a],results[b]))
    effects_table = effects(results,batches)
    out.mkdir(exist_ok=False)
    for name,rows in (("main",reports),("product",products),("cases",[x for r in results.values() for x in r.values()]),
                      ("flips",flips),("effects",effects_table)):
        emit(out/(name+".csv"),rows)
    write_json(out/"audit.json",dict(source=str(sample.run),manifest=sample.manifest_sha256,cohort=digest(args.pairs),
        n=len(pairs),questions=len(sample.questions),l6_audit=worker.L6_AUDIT,generated=worker.NEW,reused=worker.OLD,
        splits=splits,arms=worker.DESIGN,shards=shards,scorer=digest(score.__file__),checker=digest(__file__),
        sha={p.name:digest(p) for p in out.glob("*.csv")},
        interpretation=[
            "Bits give reference/query presence. All tails are R1 self-comparisons. Both full towers still run.",
            "10 and 01 match length, raw content, raw order and raw/text M-RoPE. No reordering across delimiters.",
            "10 precedes query rows and can influence them. 01 follows and can read them. Tail M-RoPE, causal "
            "history, attention mass and packed indices are not matched. This cannot identify mediation alone.",
            "Raw 576+576 or H24 64+24. Add 100 rows per bit. 11-10-01+00 includes nonlinear length effects.",
            "main and cases use pooled folds. Use inc_stats with expand_1 and expand_2 for primary batch folds."]))
    print(out,len(pairs),"pairs",len(sample.questions),"questions",len(worker.NEW),"new arms")


if __name__=="__main__":
    run(l6.arguments(check=True))
