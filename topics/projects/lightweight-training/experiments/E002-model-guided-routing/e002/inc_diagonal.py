"""P6. Can orientation priors or geometry explain balanced mirror scores?

Only I supplies a yes/no location gate. No new forward or selective use of
the true location. A gate error on normal items is always retained.
"""
from __future__ import annotations
import argparse
import csv
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean
from math import log1p
import json

from .config import digest
from .inc_views_check import REFS, VIEWS, QUADS, label, decode, intervals, summarize, stability
from .inc_mirror_check import vote4
from .inc_parent import emit
from .inc_score import load
from .scoring import NONE
from .runlog import write_json


def choose(scores,counts=None):
    return max(QUADS,key=lambda q:scores[q]+(0 if counts is None else log1p(counts[QUADS.index(q)])))


def scores(x,views):
    return {q:mean(x[v][label(q,v)] for v in views) for q in QUADS}


def run(views,out):
    assert not out.exists()
    audit=load(views/"audit.json")
    assert audit["status"]=="passed" and audit["sha"]["cases.csv"]==digest(views/"cases.csv")
    results={}
    with (views/"cases.csv").open() as f:
        for x in csv.DictReader(f):
            key=x["question_id"],x["variant"]
            assert (key,x["arm"]) not in results
            results[key,x["arm"]]=x
    observations=defaultdict(dict)
    for folder,meta in audit["shards"].items():
        data=Path(folder)/"answers/views.jsonl"
        assert digest(data)==meta["answers"]
        with data.open() as f:
            for x in map(json.loads,f):
                key=x["question_id"],x["variant"]
                assert x["arm"] not in observations[key] and key+tuple([x["arm"]])==tuple(x["key"])
                observations[key][x["arm"]]=x
    assert len(observations)==1376 and all(set(xs)==set(VIEWS) for xs in observations.values())
    # Each fold uses only the other 17 products in its batch, same menu.
    ref=defaultdict(list)
    def attr(key):
        row=results[key,"model"]
        return (row["batch"],key[1],row["product"])
    for key,by in observations.items():
        if results[key,"model"]["role"]=="normal":
            ref[attr(key)].append(decode(by["I"])["scores"])
    folds={}
    for b,k,c in sorted(ref):
        others=[v for (batch,vk,prod),lst in ref.items() if (batch,vk)==(b,k) and prod!=c for v in lst]
        assert len(others)==170
        folds[b,k,c]={q:mean(z[q] for z in others) for q in QUADS}
    cases=[]
    for key,by in observations.items():
        y=results[key,"model"]
        x={v:decode(row)["scores"] for v,row in by.items()}
        gate=y["raw"]
        g=json.loads(y["g24_votes"])
        h=json.loads(y["h24_votes"])
        assert sum(g)==sum(h)==24 and gate in (*QUADS,NONE)
        allh=vote4({v:row["selection"]["ranked"] for v,row in by.items()})
        # Use the mean count over views to put both sources on the same 24-vote scale.
        agg=[v/4 for v in allh["counts"]]
        meanvote=[(a+b)/2 for a,b in zip(g,agg)]
        assert sum(agg)==sum(meanvote)==24
        c={q:x["I"][q]-folds[attr(key)][q] for q in QUADS}
        d=scores(x,("I","HV"))
        m=scores(x,VIEWS)
        zero={q:0. for q in QUADS}
        pred={a:results[key,a]["forced"] for a in ("h24","g24","model","mirrors","mirrors+g24","mirrors+h24")}
        assert choose(m)==pred["mirrors"] and choose(m,g)==pred["mirrors+g24"] and choose(m,h)==pred["mirrors+h24"]
        pred.update({"I-centered":choose(c),"I-centered+g24":choose(c,g),"I-HV":choose(d),
                     "I-HV+g24":choose(d,g),"I-HV+h24":choose(d,h),
                     "vote4":allh["label"],"vote4+g24":choose(zero,meanvote),
                     "mirrors+vote4":choose(m,agg),"mirrors+vote4+g24":choose(m,meanvote)})
        for arm,forced in pred.items():
            gated=forced if gate in QUADS else NONE
            if (key,arm) in results:
                assert gated==results[key,arm]["gated"]
            views_used=2 if arm.startswith("I-HV") else 4 if "vote4" in arm or "mirrors" in arm else 1
            calls=1 if arm.startswith("vote4") else views_used
            fields={t:y[t] for t in ("pair_id","question_id","role","product","camera","batch","code","area",
                                      "truth","variant","raw")}
            cases.append(dict(fields,arm=arm,views=views_used,lm_calls=calls,forced=forced,gated=gated,
                         correct=int(y["truth"]==gated),forced_correct=int(y["truth"]==forced)))
    products=list(summarize(cases,"product"))
    tables=dict(cases=cases,main=list(summarize(cases)),products=products,batches=list(summarize(cases,"batch")),
                stability=[r for key in ("gated","forced") for r in stability(cases,"arm",key)],
                bootstrap=list(intervals(products)),center=[dict(batch=b,variant=k,product=c,**z) for (b,k,c),z in folds.items()])
    out.mkdir(parents=True)
    for name,rows in tables.items():
        emit(out/(name+".csv"),rows)
    write_json(out/"audit.json",dict(reader=digest(__file__),source=digest(views/"audit.json"),
        questions=len(observations),metric="score only, original I gate; vote4 uses all mirror towers, no non-I decoder",
        sha={p.name:digest(p) for p in out.glob("*.csv")}))
    print(len(observations),len(cases),len(folds))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--views",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(**vars(p.parse_args()))
