"""NN01. Audit the fixed one-of-four quota using the two prior score records."""
from collections import Counter
import csv

import numpy as np

from common import read_jsonl,parent_file,save,sha
from multitask.grade import collect,item
from multitask.release import SOURCES
from revisitqa.anchor_score import verify
from scorecard import metric,dump_metrics,parents,read,table

TASKS=("class","loc","describe","reason")


def gather(data,other=None,tokens=None):
    rows=[]
    for j,(r,d,old) in enumerate(data):
        if other is not None:
            verify(d,r,other[j])
        if r["status"]!="abnormal":
            continue
        assert len(old)==5 and set(k for k,v in old)==set(TASKS)|{"ad.bad"}
        out=[]
        for key in TASKS:
            i,=[i for i,(k,v) in enumerate(old) if k==key]
            q=r["questions"][i]
            assert len(q["options"])==4
            low=old[i][1]["mean"]
            high=old[i][1]["full"]
            a,b=(d["arms"][k]["answers"][i] for k in ("mean","full"))
            info=dict(tie=sha(("NN01/v1/"+q["id"]).encode()),text=d["text"][i],scores=a["scores"][:4],
                     low=low["hit"],high=high["hit"],flip=int(low["resp"]!=high["resp"]),
                     low_tokens=len(a["tokens"]),high_tokens=len(b["tokens"]))
            if other is not None:
                z=other[j]["arms"]["mean2"]["answers"][i]
                info.update(direct=item(q,z,tokens)["hit"],direct_tokens=len(z["tokens"]))
            out.append(info)
        rows.append((r["id"],r["source"],r["sha256"],out))
    assert len(rows)==96 and len({x[2] for x in rows})==96
    assert Counter(r[1] for r in rows)==Counter({s:24 for s in SOURCES})
    rows.sort(key=lambda x:x[0])
    result={key:np.asarray([[v[key] for v in x[3]] for x in rows]) for key in rows[0][3][0]}
    result.update(src=np.array([r[1] for r in rows]),image=np.array([r[2] for r in rows]))
    return result


def restore(score):
    run,mk,origin=read(score)["inputs"]
    cfg=read(run)
    assert cfg["inputs"][0]==origin and cfg["inputs"][2]==mk
    data,model=collect(cfg["records"])
    answers=read_jsonl(parent_file(run,"answers.jsonl"))
    assert len(data)==len(answers)==144 and model==cfg["model"]=="7B"
    assert read(origin)["inputs"][:-1]==cfg["records"]
    old={}
    with parent_file(score,"ledger.csv").open() as f:
        old={v["path"]:v for v in csv.DictReader(f) if v["arm"]=="mean"}
    for arm,key in (("mean","once49"),("mean2","once98"),("full","once196")):
        hits=text=generated=n=0
        for j,(r,d,original) in enumerate(data):
            for i,q in enumerate(r["questions"]):
                a=(answers[j] if arm=="mean2" else d)["arms"][arm]["answers"][i]
                hits+=item(q,a,cfg["tokens"])["hit"]
                generated+=len(a["tokens"])
                text+=d["text"][i]
                n+=1
        assert n==712 and [hits,generated,text]==[int(old[key][k]) for k in ("correct","generated","text")]
    return gather(data,answers,cfg["tokens"])


def choose(score,tie):
    assert score.shape==tie.shape and score.shape[1]==4 and np.isfinite(score).all()
    return np.lexsort((tie,-score),axis=1)[:,0]


def tally(x):
    low,high,anchor=(x[k] for k in ("low","high","direct"))
    delta=high-low
    ans=[]
    for source in ("all",*SOURCES):
        ix=np.ones(len(low),bool) if source=="all" else x["src"]==source
        d=delta[ix]
        lo,hi,mid=low[ix],high[ix],anchor[ix]
        achievable=lo.sum(1)+d.max(1)
        ans.append(dict(source=source,n=len(d),questions=lo.size,first=lo.sum(),direct=mid.sum(),full=hi.sum(),
             uniform=lo.sum()+d.sum()/4,upper=achievable.sum(),above98=achievable.sum()-mid.sum(),
             direct_all=mid.all(1).sum(),upper_all=(achievable==4).sum(),first_all=lo.all(1).sum(),
             full_all=hi.all(1).sum(),can_gain=(d.max(1)>0).sum(),forced_loss=(d.max(1)<0).sum(),
             any_loss=(d.min(1)<0).sum(),both=((d.max(1)>0)&(d.min(1)<0)).sum(),
             can_choose=(d.max(1)>d.min(1)).sum(),ties=(d.max(1)==d.min(1)).sum(),
             possible_gain=(d>0).sum(),possible_loss=(d<0).sum(),
             base_text=x["text"][ix].sum(),repeated_min=x["text"][ix].min(1).sum(),
             repeated_max=x["text"][ix].max(1).sum()))
    return ans


def main():
    x=restore(parents()[0])
    rows=tally(x)
    table("opportunity.csv",rows)
    dump_metrics([metric("mmad.NN01","mmad","7B","upper",rows[0]["upper"],"count","opportunity.csv")])
    save("summary.json",dict(inputs=parents(),model="7B",images=96,go=bool(rows[0]["above98"]>0),
                             matched=712,tasks=TASKS))


if __name__=="__main__":
    main()
