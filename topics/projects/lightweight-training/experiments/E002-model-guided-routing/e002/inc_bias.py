"""F9. Fixed type priors under a frozen generated non-defect gate.

Apply the existing one-sided rule verbatim. The stock model's actual
answer stays untouched; counterfactual scores are always separate columns.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from .config import digest
from .inc_account import table
from .inc_qs import CODES, NONE, choose
from .inc_score import join
from .inc_stats import bootstrap
from .runlog import write_json


ARMS = {"core12.pool":(16,12), "core12.avg64":(64,12), "q16.pool":(16,72), "late24.avg64":(64,24)}
METHODS = ("raw","scores","plus_1","minus_YW","minus_ZW","constant")


def decide(method,actual,scores):
    if actual not in CODES:
        return actual
    if method=="scores":
        return max(scores,key=scores.get)
    if method=="constant":
        return "QS"
    return choose(scores,actual,method)


def labels(source,raw,hashes):
    data = source/"data"
    lock = data/"MANIFEST.sha256"
    assert digest(lock)==raw["manifest"] and raw["source"]==str(source)
    listing = {n:h for h,n in (l.split("  ",1) for l in lock.read_text().splitlines())}
    for name in ("questions.jsonl","pairs.jsonl","gaps.jsonl"):
        assert digest(data/name)==listing[name]
    hashes[str(lock)] = digest(lock)
    questions = {q["question_id"]:q for q in map(json.loads,(data/"questions.jsonl").read_text().splitlines())
                 if q["kind"]=="type"}
    pairs = {p["pair_id"]:p for p in map(json.loads,(data/"pairs.jsonl").read_text().splitlines())}
    # A view/object code mismatch can remove just the visible type question.
    gaps = [v for v in map(json.loads,(data/"gaps.jsonl").read_text().splitlines()) if v["kind"]=="type"]
    missing = {v["view_id"]+"::type" for v in gaps}
    assert len(pairs)==raw["n"] and len(missing)==len(gaps)
    for g in gaps:
        assert g["role"]=="visible" and g["reason"]=="view-code-differs-from-object-code"
        assert g["view_id"]==pairs[g["pair_id"]]["visible"]["view_id"]
    for i,p in pairs.items():
        for role in ("normal","visible"):
            key = p[role]["view_id"]+"::type"
            if key not in missing:
                assert questions[key]["pair_id"]==i and questions[key]["role"]==role
    assert not missing.intersection(questions) and len(questions)+len(missing)==2*len(pairs)
    return questions,pairs


def gather(path,root,hashes):
    meta = path.with_name("audit.json")
    audit = json.loads(meta.read_bytes())
    assert digest(path)==audit["sha"][path.name]
    hashes.update({str(meta):digest(meta),str(path):digest(path)})
    qs,pairs = labels(root/"dataset",audit,hashes)
    with path.open(newline="") as fin:
        original = {(z["arm"],z["pair_id"]):z for z in csv.DictReader(fin)}
    answers = {}
    for filename,info in audit["shards"].items():
        f = Path(filename)
        assert digest(f)==info["sha256"] and f.resolve().is_relative_to(root/"work")
        hashes[filename]=info["sha256"]
        with f.open("rb") as fin:
            for line,b in enumerate(fin,1):
                if b'::type' not in b:
                    continue
                z = json.loads(b)
                a = z["arm"]
                if a not in ARMS or z["kind"]!="type":
                    continue
                sup = z["support"]
                q = qs[z["question_id"]]
                row = join(z,q)
                assert z["variant"]=={"R1":"base","R2":"r2"}[sup] and z["asked_id"]==q["question_id"]
                i = q["pair_id"]
                mode = a+(".r2" if sup=="R2" else "")
                p = pairs[i]
                assert z["selection"]["support_view_id"]==p["support"][sup]
                assert (z["input"]["rows_ref"],z["input"]["rows_query"])==ARMS[a]
                role = {"visible":"V","normal":"N"}[q["role"]]
                actual = q["menu"].get(row["pred"],"invalid")
                assert original[mode,i][role+"_type"]==str(int(row["correct"]))
                assert original[mode,i][role+"_type_pred"]==(row["pred"] or "")
                values = {q["menu"][k]:float(z["scores"][k]) for k in sorted(q["menu"])
                          if q["menu"][k]!=NONE}
                assert set(values)==set(CODES)
                key = mode,i,role
                assert key not in answers
                pred = {m:decide(m,actual,values) for m in METHODS}
                assert pred["raw"]==actual and (actual==q["truth_semantic"])==bool(row["correct"])
                answers[key] = dict(arm=mode,pair_id=i,role=role,product=q["product"],camera=q["camera"],
                    batch=p["batch"],support=sup,question_id=q["question_id"],truth=q["truth_semantic"],
                    file=filename,line=line,**pred)
    expected = {(arm+suffix,q["pair_id"],{"visible":"V","normal":"N"}[q["role"]])
                for arm in ARMS for suffix in ("",".r2") for q in qs.values()}
    assert answers.keys()==expected and len(expected)==len(qs)*len(ARMS)*2
    return list(answers.values()),audit["manifest"]


def summary(rows):
    arms = defaultdict(list)
    for z in rows:
        arms[z["arm"],z["role"]].append(z)
    for (a,role),arm in sorted(arms.items()):
        ordered = sorted(arm,key=lambda z:z["pair_id"])
        groups,g = np.unique([z["product"] for z in ordered],return_inverse=True)
        assert len(groups)==18
        weights = bootstrap(len(groups),4000,42)[:,g]
        truth = np.array([r["truth"] for r in ordered])
        base = np.array([r["raw"] for r in ordered])
        for method in METHODS:
            pred = np.array([r[method] for r in ordered])
            old,now = base==truth,pred==truth
            if role=="N":
                assert np.array_equal(old,now)
            keep = {"all":np.ones(len(ordered),bool)}
            if role=="V":
                keep["non_QS"]=truth!="QS"
                keep.update({c:truth==c for c in sorted(CODES)})
            for b in sorted(set(r["batch"] for r in ordered)):
                keep[b] = np.array([z["batch"]==b for z in ordered])
            for subset,mask in keep.items():
                n = int(mask.sum())
                diff = (now.astype(int)-old.astype(int))*mask
                scale = weights @ mask
                count = weights @ diff
                rate = count[scale>0]/scale[scale>0]
                lo,hi = np.quantile(rate[1:],[.025,.975]) if len(rate)>1 else ("","")
                yield dict(arm=a,method=method,side=role,subset=subset,n=n,
                    correct=int((now&mask).sum()),raw=int((old&mask).sum()),added=int((diff>0).sum()),
                    dropped=int((diff<0).sum()),changed=int(((pred!=base)&mask).sum()),
                    omit_best=int(diff.sum()-np.bincount(g,weights=diff).max()),
                    value=float(rate[0]) if n else "",lo=lo,hi=hi,valid_draws=max(0,len(rate)-1))


def run(root,out):
    assert not out.exists()
    hashes = {}
    rows,lock = gather(root/"summary/short/cases.csv",root,hashes)
    scores = list(summary(rows))
    out.mkdir()
    table(out/"cases.csv",rows)
    table(out/"main.csv",scores)
    write_json(out/"audit.json",dict(module=digest(__file__),rule=digest(Path(__file__).with_name("inc_qs.py")),
        manifest=lock,inputs=hashes,sha={p.name:digest(p) for p in out.glob("*.csv")},
        method="Originally concrete only. Fixed one-sided QS plus one from F2b. 4000 product draws, seed 42."))
    print(len(rows),"type answers",len(scores),"aggregates")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","out"):
        p.add_argument("--"+k,type=Path,required=True)
    run(**vars(p.parse_args()))
