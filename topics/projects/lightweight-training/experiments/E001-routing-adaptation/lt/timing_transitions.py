"""Count both gains and regressions without treating timing repetitions as new questions."""
import csv
import json
import sys
import numpy as np

from .records import labels,read,REGISTER
from .locks import digest
from .score_io import check


def changes(groups,values):
    check(len(groups)==192 and len(set(groups))==192 and set(values)==set(groups),"pair keys")
    results=[]
    for a in list(values[groups[0]])[1:]:
        base=next(iter(values[groups[0]]))
        x=np.array([int(values[g][a])-int(values[g][base]) for g in groups])
        draws=np.random.default_rng(20261228).integers(len(x),size=(2000,len(x)))
        lo,hi=np.quantile(x[draws].mean(axis=1),[.025,.975])
        results.append(dict(reference=base,arm=a,n=len(x),gain=int((x>0).sum()),loss=int((x<0).sum()),
                            delta=float(x.mean()),lo=float(lo),hi=float(hi)))
    return results


def analyze(d):
    c=read(d/"config.json")
    name=c["label"]
    rec=read(REGISTER/(d.name+".json"))
    path=d/"measurements.jsonl"
    check(rec["status"]=="passed" and rec["evidence"][0]["sha256"]==digest(d/"evidence.json")
          and read(d/"evidence.json")[path.name]["sha256"]==digest(path),"receipts")
    arms=[a["name"] for a in c["timing_arms"]]
    values,truth,index={}, {},{}
    for line in path.open():
        r=json.loads(line)
        if r["repeat"]==-1:
            continue
        g=r["group_id"]
        k=(r["qid"],r["view"],r["reference"],r["field"],r["answer"])
        check(k==truth.setdefault(g,k),"different questions")
        a,rep=r["arm"],r["repeat"]
        check(a in arms and rep in range(3) and (g,a,rep) not in index,"arm or repetition mismatch")
        index[g,a,rep]=r["first_id"],r["pred"]
        v=values.setdefault(g,{a:None for a in arms})
        if not rep:
            v[a]=r["pred"]==r["answer"]
    check(len(index)==len(arms)*3*192 and len(truth)==192 and
          all(index[g,a,0]==index[g,a,1]==index[g,a,2] for g in truth for a in arms),"missing or unstable answer")
    return [dict(label=name,run=d.name,**r) for r in changes(sorted(truth),values)]


if __name__=="__main__":
    rows=[r for d in labels(*sys.argv[1:]) for r in analyze(d)]
    writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

