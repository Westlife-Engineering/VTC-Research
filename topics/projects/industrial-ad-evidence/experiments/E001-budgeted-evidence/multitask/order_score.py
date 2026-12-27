"""MF05. Invert each answer permutation before testing whether semantic answers agree."""
import sys
from collections import defaultdict

import numpy as np

from common import expired,parent_file,read_jsonl,save,sha
from multitask.grade import ALL,bootstrap,item
from multitask.orders import ARMS,rotate
from multitask.panel import panel
from multitask.prior_score import join
from multitask.vqa import ABC,parse
from scorecard import dump_metrics,metric,parents,read,table


def canonical(q,answer,permutation):
    n = len(q["options"])
    assert sorted(permutation)==list(range(n)) and n in (2,4)
    z = np.array(answer["scores"][:n],dtype=float)
    assert len(z)==n and np.isfinite(z).all()
    scores = z[np.argsort(permutation)]
    word = parse(answer["raw"],n)
    choice = permutation[ABC.index(word)] if word else -1
    return dict(raw=word,pick=choice,hit=int(choice==ABC.index(q["answer"])),scores=scores)


def summarize(q,series):
    n = len(series)
    assert n==len(q["options"])
    goal = ABC.index(q["answer"])
    hits = [u["hit"] for u in series]
    table_ = np.stack([u["scores"] for u in series])
    z = table_.mean(0)
    margin = z[goal]-np.delete(z,goal).max()
    eq = {u["pick"] for u in series}
    raw = {u["raw"] for u in series}
    return dict(first=hits[0],averaged=sum(hits)/n,all_correct=int(all(hits)),some=int(any(hits)),
                content=int(len(eq)==1 and -1 not in eq),letter=int(len(raw)==1 and None not in raw),
                invalid=sum(u["pick"]==-1 for u in series),debiased=int(margin>0),tie=int(margin==0),
                margin=margin,logits=z,hit=hits)


def checked(inputs):
    original = read(inputs[0])["inputs"]
    data,model = join(original)
    evidence = {r["id"]:(r,d,obs) for r,d,obs in data}
    priors = {a["id"]:a for a in read_jsonl(parent_file(original[-1],"answers.jsonl"))}
    observed,known = [],set()
    check = dict(same_id=0,numeric_exact=0,same_answer=0,repeat=0,repeat_same=0,repeat_exact=0)
    for rid in inputs[1:]:
        h = read(rid)
        assert h["arms"]==list(ARMS) and h["model"]==model
        assert h["calls"]==h["n"]*len(ARMS)*4 and h["panel"]==read(original[0])["panel"]
        jobs = panel(h["panel"],h["part"],h["src"])
        responses = read_jsonl(parent_file(rid,"cycle.jsonl"))
        assert len(jobs)==len(responses)==h["n"]
        for r,g in zip(jobs,responses,strict=True):
            expired()
            ref,d,obs = evidence[g["id"]]
            assert r==ref and g["id"] not in known
            known.add(g["id"])
            p = priors[g["id"]]
            assert g["questions"]==d["questions"]==p["questions"] and len(g["cycles"])==4
            for a in ARMS:
                if a!="text":
                    assert g["content"][a]==d["arms"][a]["content"]
                    assert g["selected"][a]==d["arms"][a]["selected"]
            acc = [defaultdict(list) for _ in obs]
            for j,b in enumerate(g["cycles"]):
                assert b["index"]==j and set(b["arms"])==set(ARMS)
                assert all(len(v)==len(obs) for v in b["arms"].values())
                if not j:
                    assert b["template"]==d["template"] and b["bare"]==p["alt_text"]
                for i,q in enumerate(r["questions"]):
                    prompt,perm = rotate(q,j)
                    assert b["perm"][i]==perm and b["prompts"][i]==sha(prompt.encode())
                    for a in ARMS:
                        v = b["arms"][a][i]
                        u = canonical(q,v,perm)
                        if not j:
                            prev = p["arms"][a][i] if a=="text" else d["arms"][a]["answers"][i]
                            check["same_id"] += 1
                            check["numeric_exact"] += int(v==prev)
                            check["same_answer"] += int(u["raw"]==parse(prev["raw"],len(perm)))
                        if j>=len(perm):
                            same = g["cycles"][j%len(perm)]
                            assert b["template"][i]==same["template"][i] and b["bare"][i]==same["bare"][i]
                            old = same["arms"][a][i]
                            check["repeat"] += 1
                            check["repeat_exact"] += int(old==v)
                            check["repeat_same"] += int(parse(old["raw"],len(perm))==u["raw"])
                        else:
                            acc[i][a].append(u)
            for q,(task,_),records in zip(r["questions"],obs,acc,strict=True):
                info = {k:summarize(q,v) for k,v in records.items()}
                observed.append((r,task,q,info))
    assert check["same_id"]==check["numeric_exact"]==check["same_answer"]
    return observed,model,check


def main():
    inputs = parents()[:int(sys.argv[1])]
    data,model,check = checked(inputs)
    rows,metrics,flips = [],[],[]
    for task in ALL:
        g = [(r,q,x) for r,t,q,x in data if t==task]
        if not g:
            continue
        ids = list(dict.fromkeys(r["id"] for r,q,x in g))
        ix = {rid:j for j,rid in enumerate(ids)}
        idx = [ix[r["id"]] for r,q,x in g]
        groups = {r["id"]:r["source"] for r,q,x in g}
        boot = bootstrap([groups[i] for i in ids])
        denominator = np.bincount(idx)[boot].sum(1)
        arity, = set(len(q["options"]) for r,q,x in g)
        for a in ARMS:
            outcomes = [x[a] for r,q,x in g]
            row = dict(model=model,task=task,arm=a,images=len(ids),n=len(g),arity=arity)
            for key in ("first","averaged","all_correct","some","content","letter","invalid","debiased","tie"):
                row[key] = sum(x[key] for x in outcomes)
            row["mean_margin"] = np.mean([x["margin"] for x in outcomes])
            rows.append(row)
            metrics.append(metric("mmad.cycle."+task,"mmad",model+"."+a,"all_orders",
                                  row["all_correct"]/len(g),"fraction","answers.csv"))
            for base in ("full","text","reference"):
                if base==a:
                    continue
                for key in ("first","averaged","all_correct","debiased","margin"):
                    d = np.array([x[a][key]-x[base][key] for r,q,x in g])
                    v = np.bincount(idx,weights=d)[boot].sum(1)/denominator
                    lo,hi = np.percentile(v,[2.5,97.5])
                    flips.append(dict(model=model,task=task,arm=a,base=base,quantity=key,n=len(g),
                                      up=int((d>0).sum()),down=int((d<0).sum()),delta=d.mean(),lo=lo,hi=hi))
    table("answers.csv",rows)
    table("difference.csv",flips)
    dump_metrics(metrics)
    save("summary.json",dict(model=model,inputs=inputs,checks=check,questions=len(data),
                             images=len({r["id"] for r,t,q,x in data}),bootstrap=4096,seed=2481))


if __name__=="__main__":
    main()
