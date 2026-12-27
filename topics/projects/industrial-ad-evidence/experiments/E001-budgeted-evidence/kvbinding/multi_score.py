"""Read MF pilot predictions with NR02's scorer and image-level paired bootstrap."""
import sys
import numpy as np

from common import parent_file,read_jsonl,save
from kvbinding.score import check_info,contrasts
from kvreduce.multi_score import score
from multitask.grade import TASK,item
from multitask.panel import panel
from scorecard import parents,read,table,metric,dump_metrics


def main():
    assert sys.argv[1:] in ([],["paired"])
    paired=len(sys.argv)>1
    ids=parents()
    cohort,nr,nw=ids[:3]
    h=read(nw)
    assert h["panel"]==cohort and h["inputs"][3]==nr
    assert h["part"]=="pilot" and h["n"]==24 and h["cap"]==8 and h["model"]=="7B"
    if paired:
        from kvbinding.pair_score import records,METHODS,PAIRS
        methods,pairs=METHODS,PAIRS
        tests=records(nw,nr,h,"id")
        prior=read_jsonl(parent_file(nr,"answers.jsonl"))
        origins=tuple(dict.fromkeys(base for base,arm in pairs))
    else:
        tests,prior=(read_jsonl(parent_file(x,"answers.jsonl")) for x in (nw,nr))
        methods,pairs=contrasts(h)
        table("checks.csv",check_info(tests,prior,methods))
        origins=("full.intact","repeat.intact","full.k","repeat.k")
    groups=[]
    for r,x,y in zip(panel(cohort,"pilot"),tests,prior,strict=True):
        assert r["id"]==x["id"]==y["id"]
        assert [q["id"] for q in r["questions"]]==x["questions"]==y["questions"]
        assert all(len(x["answers"][k])==len(r["questions"]) for k in methods)
        items=[]
        for i,q in enumerate(r["questions"]):
            task=TASK[q["task"]]
            if task=="ad":
                task += ".bad" if r["status"]=="abnormal" else ".good"
            values={}
            for k in methods:
                a=x["answers"][k][i]
                m=item(q,a,h["tokens"])
                u=np.array(a["scores"][:len(q["options"])])
                values[k]=dict(**m,logits=u-u.mean(),seq=a["tokens"])
            items.append((task,values))
        groups.append((r["source"],r["status"],items))
    assert sum(len(q) for s,t,q in groups)==119
    rows,moves,drift=score(groups,methods,pairs,origins)
    drift=[r for r in drift if (r["base"],r["arm"]) in pairs]
    for name,d in (("read",rows),("moves",moves),("drift",drift)):
        table(name+".csv",d)
    dump_metrics([metric("paired MF 7B" if paired else "binding MF 7B","mmad",r["arm"],"answer",r["hit"],"correct","read.csv")
                  for r in rows if r["task"]=="all"])
    save("summary.json",dict(inputs=ids,panel=cohort,n=len(groups),questions=119,model=h["model"],
                             bootstrap="by image, 5000, percentile 95%, seed 270854"))


if __name__=="__main__":
    main()
