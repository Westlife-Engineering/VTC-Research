"""NR02. Every question reads the same stored prefix independently. Score by image and task."""
import numpy as np

from common import parent_file,read_jsonl,save
from kvreduce.score import METHODS,PAIRS,state_info
from multitask.grade import TASK,ALL,item
from multitask.panel import panel
from scorecard import parents,read,table,metric,dump_metrics


def collect(ids):
    info = read(ids[1])
    assert info["panel"]==ids[0] and info["methods"]==list(METHODS)
    assert info["part"]=="pilot" and info["n"]==24 and info["cap"]==8
    z = read_jsonl(parent_file(ids[1],"answers.jsonl"))
    layout,audits = state_info(z)
    groups = []
    for r,y in zip(panel(ids[0],"pilot"),z,strict=True):
        assert r["id"]==y["id"] and [q["id"] for q in r["questions"]]==y["questions"]
        assert all(len(y["answers"][k])==len(r["questions"]) for k in METHODS)
        items = []
        for i,q in enumerate(r["questions"]):
            task = TASK[q["task"]]
            if task=="ad":
                task += ".bad" if r["status"]=="abnormal" else ".good"
            values = {}
            for k in METHODS:
                a = y["answers"][k][i]
                m = item(q,a,info["tokens"])
                u = np.array(a["scores"][:len(q["options"])])
                values[k] = dict(**m,logits=u-u.mean(),seq=a["tokens"])
            items.append((task,values))
        groups.append((r["source"],r["status"],items))
    assert sum(len(q) for s,t,q in groups)==119
    return info,layout,audits,groups


def score(data,methods=METHODS,pairs=PAIRS,origins=("full","repeat")):
    scores,moves,paths = [],[],[]
    for name in ("all","abnormal","normal",*ALL):
        images = [[q for task,q in qs if name in ("all",t,task)] for s,t,qs in data]
        images = [v for v in images if v]
        assert images
        vals = [q for v in images for q in v]
        meta = dict(task=name,images=len(images),n=len(vals))
        for k in methods:
            m = [q[k] for q in vals]
            scores.append(dict(**meta,arm=k,hit=sum(u["hit"] for u in m),valid=sum(u["valid"] for u in m),
                               strict=sum(u["strict"] for u in m),gap=np.mean([u["margin"] for u in m]),
                               whole=sum(all(q[k]["hit"] for q in v) for v in images)))
            for base in origins:
                if k==base:
                    continue
                paths.append(dict(**meta,arm=k,base=base,
                    rms=np.sqrt(np.mean([np.mean((q[k]["logits"]-q[base]["logits"])**2) for q in vals])),
                    agrees=sum(q[k]["resp"]==q[base]["resp"] for q in vals),
                    exact=sum(q[k]["seq"]==q[base]["seq"] for q in vals),
                    frame=sum(all(q[k]["resp"]==q[base]["resp"] for q in v) for v in images)))
        for base,arm in pairs:
            gains = np.array([q[arm]["hit"]-q[base]["hit"] for q in vals])
            art = [sum(q[arm]["hit"]-q[base]["hit"] for q in v) for v in images]
            ledger = np.array(art)
            idx = np.random.default_rng(270854).integers(len(art),size=(5000,len(art)))
            lo,hi = np.percentile(ledger[idx].sum(1),[2.5,97.5])
            assert ledger.sum()==gains.sum()
            moves.append(dict(**meta,base=base,arm=arm,delta=int(gains.sum()),lo=lo,hi=hi,
                         saved=int((gains>0).sum()),lost=int((gains<0).sum()),
                         up=int((ledger>0).sum()),down=int((ledger<0).sum())))
    return scores,moves,paths


def main():
    ids = parents()
    h,layout,audits,data = collect(ids)
    rows,moves,drift = score(data)
    for name,d in (("read",rows),("moves",moves),("drift",drift),("storage",layout),("checks",audits)):
        table(name+".csv",d)
    dump_metrics([metric("cached MMAD "+h["model"],"mmad",v["arm"],"hit",v["hit"],"correct","read.csv")
                  for v in rows if v["task"]=="all"])
    save("summary.json",dict(inputs=ids,panel=ids[0],n=len(data),questions=119,model=h["model"],
                             bootstrap="by image, 5000, percentile 95%, seed 270854"))


if __name__=="__main__":
    main()
