"""O6 acceptance. Check the full crossing, including natural O5 readouts."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_spacing as w, inc_spacing_op as op, inc_history_check as ck
from .inc_account import verify_source, table
from .inc_fuse import require, read
from .config import digest
from .runlog import write_json

h = w.h
c = ck.c
KEY = ("model","support","camera_mode","question_id")


def layer1(receipts):
    """The first layer is a factorial intervention on the exact same input.

    At later layers the live states necessarily are allowed to differ.
    """
    require({"i","m","t"}<=receipts.keys()<=set(w.ARMS), "missing phase operation")
    a = {k:dict(zip(op.MEASURES,z["doses"][0],strict=True)) for k,z in receipts.items()}
    for field in ("mass","cell","region","window"):
        before,after = field+"_before",field+"_after"
        for z in a.values():
            require(abs(z[before]-a["t"][before])<1.e-6,"different initial states")
        p,q = ("m","i") if field=="mass" else ("i","m")
        require(abs(a[p][after]-a["t"][after])<1.e-6 and abs(a[q][after]-a["t"][before])<1.e-6,
                "wrong first-layer factorial terms")
    return {arm:{name:r[name] for name in op.MEASURES[:14]} for arm,r in a.items()}


def rows(summary):
    changed = op.MEASURES.index("changed")
    for keys,values in sorted(summary.items()):
        arr = np.asarray(values,dtype=np.float64)
        require(arr.shape==(len(values),28,len(op.MEASURES)), "dose dimensions")
        for j,avg in enumerate(arr.mean(0),1):
            z = dict(zip(("model","support","camera_mode","arm","role","direct"),keys,strict=True))
            z.update(layer=j,n=len(values),min_changed=int(arr[:,j-1,changed].min()),
                     max_changed=int(arr[:,j-1,changed].max()))
            z.update(zip(op.MEASURES,avg,strict=True))
            yield z


def audit(root,wave):
    parent = h.history(root)
    proof = {}
    sample = h.Sample(root/"dataset")
    pairs,groups,manifest = c.cohort(root/"dataset/data",proof)
    require(manifest==h.X_MANIFEST==sample.manifest_sha256 and len(groups)==720,"X population")
    entries,_ = h.b8.index(parent)
    for name in ("audit.json","inputs.jsonl"):
        path = parent/"summary/subspace-design"/name
        proof[str(path)] = digest(path)
    refs = h.references(entries)
    donors = h.camera.allocation(sample)
    queue = c.load(root/f"config/{wave}.queue.json",proof)
    snap = verify_source(root,wave,queue)
    proof[str(root/f"provenance/{wave}/source.tar.gz")] = snap["tar_sha256"]
    require(len(queue["jobs"])==32 and all(j["cmd"][0]=="e002.inc_spacing" for j in queue["jobs"]),"O6 queue")
    known, lms = {}, {}
    for m in w.GAPS:
        old = h.j5(parent,m,proof)
        lms[m] = ck.score.tokenizer(m)
        for s in h.SUP:
            known[m,s] = w.parents(root,m,s,sample.pairs,sample,old,proof)
    with (root/"summary/history/cases.csv").open() as f:
        answers = [z for z in csv.DictReader(f) if z["arm"]=="a"]
        originals = {tuple(z[k] for k in KEY):z for z in answers}
    require(len(answers)==len(originals)==5760, "O5 score crossing")
    cases,first_scores,counts,summary = [],[],Counter(),defaultdict(list)
    seen,inv = set(),{}
    for folder,part,s,files,cmd in c.jobs(root,wave,manifest,proof,"e002.inc_spacing"):
        cfg = folder/"provenance/spacing.json"
        doc = c.load(cfg,proof)
        m = doc["model"]
        fp = proof[str(cfg)]
        require(len(cmd)==9 and dict(zip(cmd[1::2],cmd[2::2],strict=True))==
                {"--source":str(root/"dataset"),"--pairs":str(folder/"pairs.json"),"--support":s,"--model":m}
                and doc==w.header(root/"dataset",folder/"pairs.json",m,s,files),"O6 shard header")
        log = json.loads(read(folder/"logs/timing.jsonl",proof).splitlines()[-1])
        latest = c.load(folder/"logs/latest.json",proof)
        require(log["name"]=="inc-spacing" and log["status"]=="passed" and log["fingerprint"]==fp
                and log["pid"]==latest["pid"] and latest["code"]==0, "O6 process identity")
        raw = folder/"answers/spacing.jsonl"
        proof[str(raw)] = digest(raw)
        count = Counter(pairs=len(part))
        history,banks = known[m,s]
        with raw.open("rb") as stream:
            for i in part:
                p = pairs[i]
                require((m,s,i) not in seen, "duplicate assignment")
                seen.add((m,s,i))
                first = i==part[0]
                for mode,k in zip(h.MODES,h.SUP[s],strict=True):
                    rid = donors[i][k]
                    count.update({"paired_tower":2} if m=="ad" else {"single_query":2,"single_ref":1})
                    for role,item in sample.sides(p):
                        v = item["view_id"]
                        qid = v+"::binary"
                        q = sample.by_question[qid]
                        baseline = originals.pop((m,s,mode,qid))
                        old,loc = history[k,qid]
                        sel = old["selection"]
                        inp = ck.physical(sel,lms[m],q,m,s,rid,entries[m,s,v],refs[m,rid])
                        receipts = {}
                        detail = {t:p[t] for t in ("pair_id","product","batch","camera","bin","code")}
                        detail.update(model=m,support=s,camera_mode=mode,role=role,view_id=v,
                                      question_id=qid,ref_id=rid,shard=folder.name)
                        for a in w.ARMS:
                            origin = ("replay" if first else "reuse") if a=="a" else "new"
                            count.update(tests=1,**{origin:1})
                            if origin=="reuse":
                                row = old
                            else:
                                row = json.loads(next(stream))
                                require(row["key"]==[mode,a,qid] and row["test"]=="inc-spacing" and
                                    row["variant"]==row["arm"]==a and row["model"]==m and row["source_key"]==k
                                    and row["support"]==s and row["camera_mode"]==mode and row["origin"]==origin
                                    and row["selection"]==sel and row["status"]=="passed" and row["fingerprint"]==fp
                                    and row["parent"]==loc and 0<=row["seconds"]<np.inf, "O6 record")
                                if a=="a":
                                    w.compare(row,old)
                                r = receipts[a] = row["receipt"]
                                op.validate(r,m,a,first)
                                w.bind(r,m,a,first,banks[i,k],row["answer"]["steps"])
                                require(inv.setdefault(m,r["inv_freq_sha"])==r["inv_freq_sha"],"frequencies changed")
                                count.update(generations=1,tokens=row["answer"]["steps"])
                                summary[m,s,mode,a,role,int(first)].append(r["doses"])
                            require(row["input"]==inp and row["asked_id"]==qid and
                                row["body_sha256"]==hashlib.sha256(q["body"].encode()).hexdigest() and
                                all(row[t]==q[t] for t in ("question_id","view_id","pair_id","role","kind","product",
                                    "camera","small_batch","defect_code","area_bin","truth_letter","truth_semantic")),
                                "O6 alignment")
                            y = ck.score.decode(row,q,lms[m])
                            if a=="a":
                                require(all(baseline[t]==("" if val is None else str(val)) for t,val in y.items())
                                        and baseline["ref_id"]==rid, "O5 natural endpoint")
                            cases.append(dict(detail,arm=a,origin=origin,**y))
                        for a,z in layer1(receipts).items():
                            first_scores.append(dict(detail,arm=a,**z))
            require(not stream.read(1),"extra O6 records")
        require(log["counts"]==dict(count) and log["notes"]==dict(answers=proof[str(raw)],n=count["generations"]),
                "worker ledger")
        counts.update(count)
    require(not originals and len(seen)==1440 and len(cases)==23040 and counts["replay"]==128 and
            counts["reuse"]==5632 and len(first_scores)==counts["generations"]==17408 and len(inv)==2,
            "O6 crossing")
    return proof,counts,inv,dict(cases=cases,readers=ck.readers(cases),layers=list(rows(summary)),first=first_scores)


def save(root,stage,out):
    require(__debug__ and out==root/"summary/spacing" and not out.exists()
            and stage in ("spacing01","spacing01b"), "fresh O6 audit")
    proof,counts,inv,export = audit(root,stage)
    require(all(digest(path)==v for path,v in proof.items()), "stale O6 evidence")
    out.mkdir()
    for name,records in export.items():
        table(out/(name+".csv"),records)
    write_json(out/"audit.json",dict(stage=stage,root=str(root),manifest=h.X_MANIFEST,n=360,
        inputs=proof,counts=dict(counts),frequencies=inv,command=shlex.join(sys.orig_argv),module=digest(__file__),
        modules={str(m.__file__):digest(m.__file__) for m in (w,op,h,ck,ck.score,c,h.b8,h.swap,h.camera)},
        sha={p.name:digest(p) for p in out.glob("*.csv")},
        scope="Only query-to-normal logits have a different gap. Same 576+576 natural template and O5 banks. "
        "The first-layer checks compare the same inputs. Later layers follow each intervention's live path. "
        "Reconstruction diagnostics are restricted to the first pair of every shard."))
    print(out,counts,{k:len(v) for k,v in export.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--stage",required=True)
    p.add_argument("--out",type=Path,required=True)
    save(**vars(p.parse_args()))
