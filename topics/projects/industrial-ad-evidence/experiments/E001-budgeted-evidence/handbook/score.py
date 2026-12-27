"""OQ01. An option is addressed by its title even when its explanation has been deliberately switched."""
from itertools import product
import re
import sys

import numpy as np

from common import expired,parent_file,read_jsonl,save
from handbook.panel import CHAPTERS,FORMS,PHASE,retrieve
from handbook.read import ARMS,KEYS,LIMIT
from scorecard import dump_metrics,metric,parents,read,table

METHODS = (*ARMS,"blind")


def prediction(z,j,strict=False):
    raw = z["raw"].strip()
    if not strict:
        raw = raw.removesuffix(".")
    return (int(raw=="B")^j) if z["stop"]=="eos" and raw in ("A","B") else -1


def margin(z,j):
    a,b = z["scores"]
    return (a-b)*(-1 if j else 1)


def collect(ids,n):
    q,t,prompts = retrieve(ids[0])
    label = {v["ticket"]:v for v in t}
    records,meta,audit = [],set(),[]
    for rid in ids[1:n+1]:
        h = read(rid)
        assert h["inputs"][0]==ids[0] and h["keys"]==list(KEYS) and h["arms"]==list(ARMS) and h["cap"]==LIMIT
        assert h["calls"]==6*h["n"]+2*h["groups"] and len(h["checks"])==12
        audit.extend(h["checks"])
        ctr = read(rid,"blind.json")
        assert set(ctr)==set(h["layouts"]) and all(c in prompts for c in ctr)
        jobs = [x for x in q if x["split"]==h["phase"] and x["category"] in ctr]
        assert len(jobs)==h["n"]
        meta.add((h["model"],h["phase"]))
        for g,row in zip(jobs,read_jsonl(parent_file(rid,"out.jsonl")),strict=True):
            expired()
            c = g["category"]
            truth = label[g["ticket"]]
            assert row["ticket"]==g["ticket"] and row["digest"]==truth["digest"]==g["sha256"]
            assert row["category"]==truth["category"]==c and truth["defect"]==CHAPTERS[c][truth["kind"]]
            assert row["grid"]==[[[1,28,28]],[[1,14,14]]] and len(row["repairs"])==2
            assert tuple(row["arms"])==ARMS
            for a,info in row["arms"].items():
                assert info["slots"]==(196 if a=="full" else 49)
                assert len(set(info["coords"]))==info["slots"]
            states = {}
            for a in METHODS:
                x = row["arms"][a] if a!="blind" else ctr[c]
                answers = x["answers"]
                layout = h["layouts"][c] if a!="blind" else x
                lengths = dict(zip(KEYS,layout["tokens"],strict=True))
                assert len(set(layout["template"]))==10 and set(answers)==set(KEYS)
                assert all(len(v["scores"])==2 and 0<len(v["tokens"])<=LIMIT for v in answers.values())
                for form in FORMS:
                    k = [form+str(j) for j in (0,1)]
                    assert lengths[k[0]]==lengths[k[1]]<=lengths["label0"]+147
                    z = [answers[key] for key in k]
                    pred = [prediction(u,j) for j,u in enumerate(z)]
                    strict = [prediction(u,j,True) for j,u in enumerate(z)]
                    m = [margin(u,j) for j,u in enumerate(z)]
                    states[a,form] = dict(pred=pred,strict=strict,score=m,text=lengths[k[0]],slots=0 if a=="blind" else x["slots"],
                        tokens=sum(len(u["tokens"]) for u in z),caps=sum(u["stop"]!="eos" for u in z))
            records.append((truth,states,any(row["repairs"])))
    assert len(meta)==1
    m,phase = meta.pop()
    assert len(records)==len({r["digest"] for r,s,l in records})==(32 if phase=="pilot" else 64)
    return m,phase,records,dict(checks=len(audit),top=sum(z["top_match"] for z in audit),
        diff=max(z["diff"] for z in audit),repairs=sum(x[2] for x in records))


def compare(q,y,idx):
    z = np.array([v["score"] for v in q])
    p = np.array([v["pred"] for v in q])
    s = np.array([v["strict"] for v in q])
    valid = (p>=0).all(1)
    correct = p==y[:,None]
    aligned = z*(1-2*y[:,None])
    gaps = z[idx[:,0]]-z[idx[:,1]]
    paired = correct.all(1)[idx].all(1)
    assert np.all(y[idx[:,0]]==0) and np.all(y[idx[:,1]]==1)
    out = dict(n=len(y),hit=correct.sum(),valid=(p>=0).sum(),bare=(s==y[:,None]).sum(),
                   both=correct.all(1).sum(),neither=(~correct).all(1).sum(),
                   consistent=((p[:,0]==p[:,1])&valid).sum(),other_first=(p==1).sum(),
                   mean_margin=aligned.mean(),letter_bias=(z[:,0]-z[:,1]).mean()/2,
                   both_margin=(aligned>0).all(1).sum(),ties=(z==0).sum(),caps=sum(v["caps"] for v in q))
    pair = dict(pairs=len(idx),gap=gaps.mean()/2,direction=(gaps>0).sum(),
                   two_directions=(gaps>0).all(1).sum(),ties=(gaps==0).sum(),four_right=paired.sum())
    return dict(correct=correct,z=z,p=p,paired=paired,direct=(gaps>0).all(1)),out,pair


def transitions(new,old):
    out = dict(changed=(new["p"]!=old["p"]).sum())
    for k,tag in (("correct",""),("paired","four_"),("direct","dir_")):
        a,b = new[k],old[k]
        out[tag+"gain"] = (a&~b).sum()
        out[tag+"loss"] = (~a&b).sum()
        out[tag+"shared"] = (a&b).sum()
        if k=="correct":
            a,b = a.all(1),b.all(1)
            out.update(both_gain=(a&~b).sum(),both_loss=(~a&b).sum(),both_shared=(a&b).sum())
    return out


def evaluate(m,phase,data):
    answers,signal,moves,work = [],[],[],[]
    for group in ("all",*CHAPTERS):
        expired()
        rows = [(u,v) for u,v,r in data if group in ("all",u["category"])]
        truth = np.array([u["kind"] for u,v in rows])
        idx = np.array([(i,j) for i,(a,_) in enumerate(rows) for j,(b,_) in enumerate(rows)
                     if a["category"]==b["category"] and a["kind"]==0 and b["kind"]==1])
        assert len(idx)==len(rows)*(1 if phase=="pilot" else 2)
        meta = dict(model=m,phase=phase,group=group)
        stats = {}
        for a,k in product(METHODS,FORMS):
            q = [v[a,k] for u,v in rows]
            state,r,w = compare(q,truth,idx)
            stats[a,k] = state
            if a=="blind":
                assert w["ties"]==2*len(idx) and w["four_right"]==0
            answers.append(dict(**meta,arm=a,form=k,**r))
            signal.append(dict(**meta,arm=a,form=k,**w))
            lengths = np.array([x["text"]+x["slots"] for x in q])
            extra = lengths-np.array([v["full","label"]["text"]+196 for u,v in rows])
            work.append(dict(**meta,arm=a,form=k,n=len(q),visual=q[0]["slots"],prefill_min=lengths.min(),
                       prefill_max=lengths.max(),prefill_mean=lengths.mean(),extra_min=extra.min(),extra_max=extra.max(),
                       generated=sum(x["tokens"] for x in q)))
        for a,k in product(ARMS,FORMS):
            options = [("full",k),(a,"label"),("full","label")]
            if k=="linked":
                options.extend([(a,"crossed"),(a,"entry"),(a,"notes")])
            if a=="small":
                options.append(("mean",k))
            for b,t in dict.fromkeys(options):
                if (a,k)==(b,t):
                    continue
                moves.append(dict(**meta,arm=a+"."+k,vs=b+"."+t,n=len(rows),pairs=len(idx),
                           **transitions(stats[a,k],stats[b,t])))
    return answers,signal,moves,work


def main():
    ids = parents()
    m,phase,data,audit = collect(ids,int(sys.argv[1]))
    t = evaluate(m,phase,data)
    for k,r in zip(("answers","contrast","moves","budget"),t,strict=True):
        table(k+".csv",r)
    dump_metrics([metric("manual "+m+" "+phase,"mmad",q["arm"]+"."+q["form"],"paired order correct",
                         q["both"],"count","answers.csv") for q in t[0] if q["group"]=="all"])
    save("summary.json",dict(inputs=ids,model=m,n=len(data),phase=phase,**audit))


if __name__=="__main__":
    main()
