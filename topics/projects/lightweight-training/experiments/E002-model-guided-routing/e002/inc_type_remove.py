"""F8. Can the effect of removing matching normal content rank type answers?

This is a score-only test. Keep the originally generated non-defect/invalid
decisions. For a concrete response, use only the two conditional score
vectors for the same view, never its paired item or ground truth.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np

from .config import digest
from .inc_account import table
from .inc_stats import bootstrap
from .runlog import write_json

NONE = "no-visible-defect"
DEFECTS = frozenset("AK BX CH HS PS QS YW ZW".split())
ARMS = ("base","cross","self","normal","rotated")


def conditional(margins):
    """Invert s_i = logit_i - logsumexp(logits_except_i), omitting none."""
    lp = -np.logaddexp(0.,-np.asarray(margins,dtype=float))
    assert len(lp)==8 and np.isfinite(lp).all() and abs(np.logaddexp.reduce(lp))<1e-10
    return lp


def rank(group,menu):
    options = [v for _,v in sorted(menu.items()) if v!=NONE]
    assert len(options)==8 and set(options)==DEFECTS and set(group)==set(ARMS)
    lp = {k:conditional([float(z[c]) for c in options]) for k,z in group.items()}
    raw = group["base"]["actual"]
    m = lp["base"]
    scores = {"original":m,"rerank":m,"add1":m+(np.asarray(options)=="QS"),
              "diff":m-lp["self"], **{a:m+(m-lp[a]) for a in ARMS[1:]}}
    for method,score in scores.items():
        top = np.max(score)
        forced = options[int(np.argmax(score))]
        if method=="original":
            assert forced==group["base"]["forced"]
        actual = forced if raw in DEFECTS and method!="original" else raw
        yield method,actual,forced,int(np.count_nonzero(score==top)>1)


def summarize(rows):
    grouped = defaultdict(dict)
    for z in rows:
        key = z["model"],z["side"],z["method"]
        i = z["pair_id"]
        assert i not in grouped[key]
        grouped[key][i] = z
    for (model,side,method),by in sorted(grouped.items()):
        ids = sorted(by)
        assert len(ids)==360
        products,cat = np.unique([by[i]["product"] for i in ids],return_inverse=True)
        assert len(products)==18
        mult = bootstrap(18,4000,42)[:,cat]
        for ref in dict.fromkeys(("original","self")):
            if ref==method:
                continue
            base = grouped[model,side,ref]
            for key in (("correct","rank1") if side=="V" else ("correct",)):
                x,y = [np.array([d[i][key] for i in ids],bool) for d in (by,base)]
                delta = x.astype(int)-y.astype(int)
                byproduct = np.bincount(cat,weights=delta)
                estimates = mult @ delta / mult.sum(axis=1)
                lo,hi = np.quantile(estimates[1:],[.025,.975])
                info = dict(model=model,side=side,method=method,reference=ref,metric=key,n=len(ids),
                    count=int(x.sum()),base=int(y.sum()),added=int((x&~y).sum()),dropped=int((y&~x).sum()),
                    actual_changed=sum(by[i]["actual"]!=base[i]["actual"] for i in ids),
                    remove_best=int(delta.sum()-byproduct.max()),contrast=estimates[0],lo=lo,hi=hi,
                    products_won=int((byproduct>0).sum()),products_lost=int((byproduct<0).sum()))
                for label in ("expand_1","expand_2","QS","ZW","HS","AK","CH","PS","BX"):
                    keep = [by[i]["batch" if label.startswith("expand") else "code"]==label for i in ids]
                    info[label+"_n"]=int(sum(keep))
                    info[label]=int(delta[keep].sum())
                yield info


def run(root,out):
    parent=root/"summary/counterpart"
    data=root/"dataset/data"
    manifest=data/"MANIFEST.sha256"
    audit=parent/"audit.json"
    meta=json.loads(audit.read_bytes())
    source=parent/"cases.csv"
    assert not out.exists() and digest(source)==meta["sha"]["cases.csv"]
    questions=data/"questions.jsonl"
    assert digest(manifest)==meta["manifest"]
    targets={n:h for h,n in (l.split("  ",1) for l in manifest.read_text().splitlines())}
    assert digest(questions)==targets[questions.name]
    qs = {q["question_id"]:q for q in map(json.loads,questions.read_text().splitlines()) if q["kind"]=="type"}
    assert len(qs)==720
    by = defaultdict(dict)
    with source.open(newline="") as fin:
        for z in csv.DictReader(fin):
            location=z["model"],z["question_id"]
            assert z["arm"] not in by[location]
            by[location][z["arm"]]=z
    rows=[]
    for (model,i),g in sorted(by.items()):
        b,q=g["base"],qs[i]
        assert (b["pair_id"],b["truth"],b["product"])==(q["pair_id"],q["truth_semantic"],q["product"])
        for method,actual,forced,tie in rank(g,q["menu"]):
            seen = int(actual==q["truth_semantic"])
            strict = int(forced==b["code"] and not tie)
            if method=="original":
                assert (seen,strict)==(int(b["correct"]),int(b["rank1"]))
            if b["side"]=="N":
                assert seen==int(b["correct"])
            rows.append(dict(model=model,side=b["side"],pair_id=b["pair_id"],question_id=i,product=q["product"],
                batch=b["batch"],code=b["code"],truth=b["truth"],method=method,actual=actual,correct=seen,
                forced=forced,tie=tie,rank1=strict))
    assert len(rows)==1440*8
    out.mkdir()
    summary=list(summarize(rows))
    table(out/"cases.csv",rows)
    table(out/"summary.csv",summary)
    write_json(out/"audit.json",dict(module=digest(__file__),manifest=digest(manifest),questions=digest(questions),
        source=digest(source),previous=digest(audit),draws=4000,seed=42,
        note="Conditional log probabilities over eight concrete answers, ties broken by earlier letter for "
        "the score-only choice. rank1 counts strict first only. Actual original non-concrete decisions fixed.",
        sha={p.name:digest(p) for p in out.glob("*.csv")}))
    print(len(rows),"rows",len(summary),"contrasts")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","out"):
        p.add_argument("--"+k,type=Path,required=True)
    run(**vars(p.parse_args()))
