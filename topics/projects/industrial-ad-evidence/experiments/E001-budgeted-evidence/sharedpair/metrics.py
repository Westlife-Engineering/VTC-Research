"""MD01. Each synthetic comparison gives two independent answers with one layout."""
from itertools import product
import numpy as np
import pandas as pd
from common import OUT,save,parent_file,read_jsonl
from scorecard import parents,read
from semanticpair.extract import read_gap
from sharedpair.design import CODES,WORDS,answer

METRICS=("shape","colour","joint","wrong","free","joint_free","mass","all4",
         "shape_margin","colour_margin","change","strict_shape","strict_colour")


def decode(meta,labels,arm,obs):
    scores=[]
    s,k=meta["s"],meta["k"]
    for h in CODES:
        side={w:answer(s,k,w,h) for w in WORDS}
        raw={w:read_gap(obs[w+"."+h],labels) for w in WORDS}
        m={w:side[w]*raw[w][0] for w in WORDS}
        free={w:side[w]*raw[w][1]>0 for w in WORDS}
        for u,v in product(("line","dot"),("red","blue")):
            a,b=m[u],m[v]
            ascore,bscore=raw[u][0],raw[v][0]
            scores.append(dict(id=meta["id"],product=meta["product"],j=meta["j"],s=s,k=k,header=h,
                               question=u+"-"+v,arm=arm,conflict=int(side[u]!=side[v]),
                               shape=int(a>0),colour=int(b>0),joint=int(a>0 and b>0),
                               wrong=int(a<=0 and b<=0),free=(free[u]+free[v])/2,joint_free=int(free[u] and free[v]),
                               mass=(raw[u][2]+raw[v][2])/2,all4=int(min(m.values())>0),
                               shape_margin=a,colour_margin=b,change=int(ascore*bscore<0),
                               strict_shape=int(min(m["line"],m["dot"])>0),
                               strict_colour=int(min(m["red"],m["blue"])>0)))
    return scores


def results(prior):
    cfg=read(prior)
    outcomes=[]
    for item in read_jsonl(parent_file(prior,"events.jsonl")):
        for arm,obs in (item.get("arms") or {"full":item["obs"]}).items():
            outcomes.extend(decode(item,cfg["labels"],arm,obs))
    df=pd.DataFrame(outcomes)
    assert df.groupby(["arm","id"]).size().eq(32).all()
    assert df.groupby(["arm","id","conflict","header","question"]).size().eq(2).all()
    assert not df.duplicated(["arm","id","s","k","header","question"]).any()
    return df


def tables(df,prefix):
    df.to_csv(OUT/(prefix+"-cases.csv"),index=False)
    for k,label in enumerate(([],["header"],["product"],["question"])):
        grouped=df.groupby(["arm","conflict"]+label)
        z=grouped[list(METRICS)].mean().reset_index()
        z["n"]=grouped.id.nunique().values
        z["pairs"]=grouped.size().values
        z.to_csv(OUT/(prefix+"-"+("-".join(label) if k else "grouped")+".csv"),index=False)


def main():
    df=results(parents()[0])
    assert len(df)==768 and df.id.nunique()==24
    tables(df,"pilot")
    conflict=df[df.conflict==1]
    both=float(conflict.joint.mean())
    shape=float(conflict["shape"].mean())
    colour=float(conflict.colour.mean())
    weak=float(conflict.groupby("header").joint.mean().min())
    decision=both>=.60 and min(shape,colour)>=.70 and weak>=.50
    save("summary.json",dict(inputs=parents(),shape=shape,colour=colour,joint=both,weak=weak,
                             proceed=decision,figures=len(df),n=24))


if __name__=="__main__":
    main()
