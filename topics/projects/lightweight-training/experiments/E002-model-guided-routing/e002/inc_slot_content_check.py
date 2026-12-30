"""CPU acceptance and matched L8 contrasts. Fixed gates come from the same
layout's L7 answers, with thresholds computed within expand_1 by product fold.
"""
from __future__ import annotations

import ast
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
import tarfile

from . import inc_ablate as l6, inc_ablate_check as check, inc_score as score, inc_slot_content as worker
from .cohort import Sample
from .config import digest
from .inc_parent import emit
from .inc_relay import selected
from .inc_slot import require
from .runlog import tensor_digest, write_json


def check_scorer(root,doc):
    """Compare scoring definitions to the accepted source, without executing the archive."""
    with tarfile.open(root/"provenance/search01/source.tar.gz","r:gz") as tar:
        frozen = tar.extractfile("e002/inc_score.py").read()
    require(hashlib.sha256(frozen).hexdigest()==doc["scorer"], "wrong historical scorer")
    def core(src):
        tree = ast.parse(src)
        tree.body = [n for n in tree.body if not isinstance(n,ast.FunctionDef)
                     or n.name not in {"verify_rows","score","main"}]
        return ast.dump(tree)
    require(core(frozen)==core(Path(score.__file__).read_bytes()), "binary scoring definitions changed")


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
    path = shard/"answers/content.jsonl"
    proof = shard/"acceptance/identity.json"
    pairfile = shard/"pairs.json"
    cmd = ["e002.inc_slot_content","--source",str(sample.run),"--pairs",str(pairfile)]
    meta = shard/"provenance/content.json"
    m,fp = check.read(meta),digest(meta)
    files = check.read(snap)["files"]
    ids = check.read(pairfile)
    require(latest["passed"] and latest["code"]==0 and latest["stage"]==wave
            and latest["name"]==job["name"]==shard.name and latest["argv"][-len(cmd):]==cmd==job["cmd"]
            and m==worker.metadata(sample,pairfile) and all(files[k]==v for k,v in m["source_files"].items())
            and job["data_sha256"]==m["manifest"] and job["pairs_sha256"]==m["pairs_sha"]
            and len(ids)==len(set(ids))==job["n"]>0 and end["event"]=="end" and end["status"]=="passed"
            and end["fingerprint"]==fp and digest(path)==end["notes"]["answers_sha"]
            and digest(proof)==end["notes"]["identity"] and end["counts"]["replays"]==2,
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


def ref_index(old):
    index = {}
    for (a,qid),row in old.items():
        sel = row["selection"]
        ref = sel["support_view_id"]
        src = sel["ref_pixels"],sel["raw_hashes"][0],sel["comparison_hashes"][0 if a=="ad-slot10" else 1]
        require(src[2] and index.setdefault(ref,src)==src, "R1 differs across L7 questions")
    return index


def verify_inputs(group,template,ref,donor,index):
    require(set(group)==set(worker.OLD)|set(worker.NEW), "arm set")
    require(len({r["selection"]["embeds_sha256"] for r in group.values()})==8, "identical intervention")
    ids,text,stem,opts = template
    hashes = {}
    own = index[ref][2]
    for b in worker.BITS:
        base = group["ad-slot"+b]
        orig = base["selection"]
        ri,qi = [list(range(576+100*int(x))) for x in b]
        pos = check.positions(ri,qi,text)
        inp = dict(rows_ref=len(ri),rows_query=len(qi),length=text+1252,text_tokens=text,
                   stem_tokens=stem,option_tokens=opts,query_index="all")
        require(base["input"]==inp and orig["template_sha256"]==ids and orig["pos_sha256"]==tensor_digest(pos)
                and orig["endpoint"]==int(pos.max())==text+199 and orig["ref_anchors"]==list(range(576))
                and orig["query_cells"]==list(range(576)) and orig["support_view_id"]==ref
                and orig["comparison_hashes"]==[own if x=="1" else None for x in b], "L7 input or position")
        for k in worker.KINDS:
            a = f"ad-slot{b}-{k}"
            row = group[a]
            sel = row["selection"]
            require(row["input"]==inp and all(sel[key]==orig[key] for key in (
                "ref_pixels","query_pixels","support","support_view_id","raw","raw_hashes",
                "query_cells","ref_anchors","comparison","template_sha256","pos_sha256","endpoint")),
                "raw input or position changed")
            require(sel["content"]==k and sel["original_comparison"]==own and sel["comparison"]==b, "slot source")
            h = sel["comparison_hashes"][0 if b=="10" else 1]
            dose = sel["dose"]
            require(h and h!=own and sel["comparison_hashes"]==[h if x=="1" else None for x in b]
                    and hashes.setdefault(k,(h,dose))==(h,dose), "layout-dependent block")
            require(all(math.isfinite(v) for name,v in dose.items() if name!="input_sha")
                    and 0<dose["changed_rows"]<=100 and 0<=dose["mean_relative"]<=dose["max_relative"]
                    and min(dose[z] for z in ("target_mean","source_mean","actual_mean"))>0, "invalid dose")
            if k=="cross":
                require(sel["donor"]==donor and sel["donor_pixels"]==index[donor][0]
                        and dose["input_sha"]==h==index[donor][2], "wrong R1 donor")
            else:
                require("donor" not in sel and "donor_pixels" not in sel, "unexpected donor")
                if k=="roll":
                    require(dose["input_sha"]==own and math.isclose(dose["actual_mean"],dose["target_mean"],
                            rel_tol=1e-5), "roll norm multiset mismatch")
                else:
                    require(dose["max_relative"]<.005, "grid norm mismatch")
    require(len({v[0] for v in hashes.values()})==3, "identical comparison replacements")
    return hashes


def fix_gates(cases,original):
    counts = {}
    require(cases.keys()==original.keys(), "fixed gate coverage")
    for target in ("10","5"):
        for metric,side in (("hit","v"),("fp","n")):
            col = "fixed_"+metric+target
            for pid,row in cases.items():
                threshold = original[pid]["t"+target]
                row["fixed_t"+target] = threshold
                row[col] = int(row[side]>threshold)
            counts[col] = sum(r[col] for r in cases.values())
    return counts


def effects(results):
    """Pair first. The final contrast tests whether content changes the 10 minus 01 gap."""
    rows = []
    for col in ("C","D","v","n","rank","both_binary","V_binary","N_binary","fixed_hit10","fixed_fp10","hit10","fp10"):
        for kind in ("base",*worker.KINDS):
            diffs = defaultdict(list)
            suffix = "" if kind=="base" else "-"+kind
            for pid in results["ad-slot10"]:
                a,b = [results[k][pid][col] for k in worker.OLD]
                u,v = [results[k+suffix][pid][col] for k in worker.OLD]
                diffs["10-01"].append(u-v)
                if suffix:
                    diffs["10-base10"].append(u-a)
                    diffs["01-base01"].append(v-b)
                    diffs["(10-01)-(base10-base01)"].append((u-v)-(a-b))
            for name,x in diffs.items():
                rows.append(dict(content=kind,metric=col,contrast=name,n=len(x),mean=mean(x),median=median(x),
                                 positive=sum(v>0 for v in x),negative=sum(v<0 for v in x)))
    return rows


def run(args):
    sample = Sample(args.source.resolve(strict=True))
    root = sample.run.parent
    pairs = {p["pair_id"]:p for p in selected(sample,args.pairs)}
    doc = worker.audit(sample,pairs.values())
    require(len(pairs)==180 and digest(args.pairs)==doc["splits"]["expand_1"], "expand_1 only")
    out = args.out.resolve()
    require(not out.exists() and out.parent==root/"summary", "new X summary path required")
    check_scorer(root,doc)
    old = worker.endpoints(doc,pairs.values(),sample)
    index = ref_index(old)
    donors = worker.donor_map(sample.support_rows)
    require(index.keys()==donors.keys()==set(donors.values()) and len(index)==90, "R1 coverage")
    require(all(sum(p["support"]["R1"]==r for p in pairs.values())==2 for r in donors), "unequal R1 exposure")
    for r,d in donors.items():
        source,target = sample.support_rows[r],sample.support_rows[d]
        require(source["label"]==target["label"]=="R1" and source["product"]!=target["product"]
                and source["camera"]!=target["camera"], "invalid donor")
    lm = check.tokenizer()
    missing = set(pairs)
    preds,geo = defaultdict(dict),defaultdict(dict)
    shards,doses = {},{}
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
                    qid = view+"::binary"
                    q = sample.by_question[qid]
                    group = {a:old[a,qid] for a in worker.OLD}
                    for a in worker.NEW:
                        row = json.loads(next(f))
                        require(row["key"]==[a,"base",qid] and row["arm"]==a and row["test"]=="inc-slot-content"
                                and row["fingerprint"]==fp and row["status"]=="passed", "shard key or fingerprint")
                        group[a] = row
                        count += 1
                    h = verify_inputs(group,check.template(lm,q["body"]),ref,donors[ref],index)
                    for k,(sha,dose) in h.items():
                        d = dict(ref=ref,content=k,origin=donors[ref] if k=="cross" else ref,block_sha=sha,**dose)
                        require(doses.setdefault((ref,k),d)==d, "query-dependent support block")
                    for a,row in group.items():
                        z = check.verify_answer(dict(row,test="inc-ablate"),lm,q)
                        z["budget"] = row["input"]["rows_ref"],row["input"]["rows_query"]
                        require(qid not in preds[a], "duplicate question")
                        preds[a][qid] = z
                        geo[a][view] = row["selection"]["query_cells"]
            require(not f.readline() and count==attest["rows"], "row count")
    require(not missing and len(preds)==8 and all(len(p)==360 for p in preds.values()), "incomplete design")
    results,reports,products,flips = {},[],[],[]
    for a in (*worker.OLD,*worker.NEW):
        row,results[a],p = score.metrics(a,preds[a],pairs,sample.items,geo[a])
        base = a if a in worker.OLD else "ad-slot"+worker.NEW[a][0]
        row.update(fix_gates(results[a],results[base]))
        reports.append(row)
        products.extend(p)
    for a in results:
        for b in results:
            if a!=b:
                flips.extend(dict(reference=a,arm=b,**r) for r in score.compare(results[a],results[b]))
    effects_table = effects(results)
    out.mkdir(exist_ok=False)
    for name,rows in (("main",reports),("product",products),("cases",[x for r in results.values() for x in r.values()]),
                      ("flips",flips),("effects",effects_table),("dose",list(doses.values()))):
        emit(out/(name+".csv"),rows)
    write_json(out/"audit.json",dict(source=str(sample.run),manifest=sample.manifest_sha256,cohort=digest(args.pairs),
        n=len(pairs),questions=360,l7_audit=worker.AUDIT,generated=worker.NEW,reused=worker.OLD,
        shards=shards,scorer=digest(score.__file__),previous_scorer=doc["scorer"],checker=digest(__file__),
        sha={p.name:digest(p) for p in out.glob("*.csv")},donors=donors,
        interpretation=[
            "10 and 01 are 676+576 and 576+676. Within each layout all raw rows, text and positions match.",
            "L7 gates use the original layout, 17 other products within expand_1. Other folds refit by arm.",
            "All 90 R1 blocks are permuted once, preserving two pairs per support. Cross changes product "
            "and camera together, so those effects cannot be separated. Offline only.",
            "Roll shifts learned queries and their row norms jointly. Grid duplicates R1 merger rows at comparison "
            "coordinates, matching per-row norms after BF16, not attention, diversity or context.",
            "The two slots still differ in absolute coordinates and causal history. No pure position inference."]))
    print(out,len(pairs),"pairs",len(worker.NEW),"new arms")


if __name__=="__main__":
    run(l6.arguments(check=True))
