"""MF03. Answer substitution and conditional retention, clustered by image, never by answer."""
import sys
from collections import defaultdict

import numpy as np

from common import expired, parent_file, read_jsonl, save
from multitask.grade import ALL, LIVE, bootstrap, collect, item, score
from multitask.prior import permutation
from multitask.release import SOURCES
from scorecard import dump_metrics, metric, parents, read, table

PROBES = ("reference","text","blank","wrong")
BASES = ("full",*PROBES,*LIVE)


def join(inputs):
    data,model = collect(inputs[:-1])
    rid = inputs[-1]
    h = read(rid)
    ans = read_jsonl(parent_file(rid,"answers.jsonl"))
    assert h["cap"]==8 and h["model"]==model and h["n"]==len(ans)==len(data)==144
    assert h["src"]=="0123" and all(x["native"] for x in h["checks"])
    assert all(read(s)["panel"]==h["panel"] and read(s)["tokens"]==h["tokens"] for s in inputs[:-1])
    index = {r["id"]:(r,d,rows) for r,d,rows in data}
    assert set(index)=={a["id"] for a in ans} and len(index)==len(ans)
    perm = permutation([r for r,d,rows in data])
    text = {}
    for a in ans:
        r,d,rows = index[a["id"]]
        alt = perm[a["id"]]
        assert a["altered"]==alt["sha256"] and a["visual"]==index[alt["id"]][1]["visual"]
        assert a["template"]==d["template"] and a["questions"]==d["questions"]
        assert len(a["alt_text"])==len(rows) and set(a["arms"])==set(PROBES[1:])
        assert all(len(v)==len(rows) for v in a["arms"].values())
        for j,(q,(task,by)) in enumerate(zip(r["questions"],rows,strict=True)):
            assert text.setdefault(d["template"][j],a["alt_text"][j])==a["alt_text"][j]
            for k,v in a["arms"].items():
                by[k] = item(q,v[j],h["tokens"])
    assert len(set(text.values()))==len(text)
    return data,model


def evidence(v):
    controls = sum(v[x]["hit"] for x in PROBES)
    f = v["full"]["hit"]
    return dict(full_unique=f and not controls, full_robust=f and controls==4,
                full_sensitive=f and controls<4, full_wrong=not f, minority=f and controls<=1,
                text_insufficient=f and not v["text"]["hit"],
                baseline_correct=f, both_wrong=not f and not controls)


def clustered(examples,arm):
    # Keep the denominator at the number of questions. Bootstrap full images within source.
    grouped = defaultdict(list)
    src = {}
    for r,v in examples:
        src[r["id"]] = r["source"]
        d = v["full"]["margin"]-v[arm]["margin"]
        grouped[r["id"]].append([1,v["full"]["hit"]-v[arm]["hit"],d,abs(d)])
    x = np.array([np.sum(g,0) for g in grouped.values()])
    z = x[bootstrap([src[i] for i in grouped])].sum(1)
    by = {}
    for j,name in enumerate(("advantage","margin_adv","margin_abs"),1):
        lo,hi = np.percentile(z[:,j]/z[:,0],[2.5,97.5])
        by.update({name:x[:,j].sum()/len(examples),name+"_lo":lo,name+"_hi":hi})
    return dict(images=len(x),**by)


def main():
    inputs = parents()[:int(sys.argv[1])]
    data,model = join(inputs)
    tasks,subsets,metrics = [],[],[]
    questions = sum(len(q) for r,d,q in data)
    assert questions==712
    for t in ALL:
        expired()
        examples = [(r,v) for r,d,q in data for task,v in q if task==t]
        for a in BASES:
            m = score([v for r,v in examples],a)
            tasks.append(dict(model=model,task=t,arm=a,**m,**clustered(examples,a)))
            metrics.append(metric("mmad.prior."+t,"mmad",model+"."+a,"correct",m["correct"],"count","tasks.csv"))
        for key in evidence(examples[0][1]):
            g = [v for r,v in examples if evidence(v)[key]]
            subsets.append(dict(model=model,task=t,group=key,n=len(g),denom=len(examples),
                                **{a:sum(v[a]["hit"] for v in g) for a in BASES}))
    table("controls.csv",subsets)
    table("tasks.csv",tasks)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=inputs,model=model,n=len(data),questions=questions,
                             controls=PROBES,unit="image",bootstrap=4096,seed=2481,sources=SOURCES))


if __name__=="__main__":
    main()
