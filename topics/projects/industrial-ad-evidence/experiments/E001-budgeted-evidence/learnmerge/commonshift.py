"""NU04. Replay candidate choices, separating pair-common and differential score shifts."""
import numpy as np

from common import expired,parent_file,read_jsonl,save
from identical.freeze import restore,LIMIT
from multitask.grade import bootstrap
from multitask.vqa import ABC,parse
from scorecard import parents,read,table,metric,dump_metrics


def mix(base,other):
    assert base.shape==other.shape and base.shape[:2]==(2,2)
    common = (other-base).mean(0,keepdims=True)
    return dict(base=base,offset=base+common,difference=other-common,both=other)


def mark(scores,truth):
    assert scores.ndim==3 and scores.shape[:2]==truth.shape==(2,2)
    wins = scores==scores.max(-1,keepdims=True)
    single = wins.sum(-1)==1
    hits = (scores.argmax(-1)==truth)&single
    return dict(hit=int(hits.sum()),four=int(hits.all()),two=int(hits.all(0).sum()),
                one=int((hits.sum(0)==1).sum()),ties=int((~single).sum()))


def get(ids):
    new,old,frozen,proof = ids[:4]
    h,b = read(new),read(old)
    assert read(proof)["inputs"][:3]==[new,old,frozen]
    assert h["base"]==old and h["model"]==b["model"] and h["tokens"]==b["tokens"]
    assert h["part"]==b["part"]=="rest" and h["frozen"]==b["frozen"]==frozen
    items = []
    for (d,rows),n,r in zip(restore(frozen,h["part"]),read_jsonl(parent_file(new,"cases.jsonl")),
                             read_jsonl(parent_file(old,"cases.jsonl")),strict=True):
        expired()
        assert d["uid"]==n["uid"]==r["uid"]
        truth = np.array([[ABC.index(q["targets"][i]) for q in d["views"]] for i in (0,1)])
        size, = {len(q["options"]) for q in d["views"]}
        outcomes = {}
        def records(z,k):
            return [s["arms"][k]["answers"] for s in z["cases"]]
        def stats(z,k):
            values = records(z,k)
            t = np.array([[u["scores"][:size] for u in x] for x in values],dtype=np.float64)
            actual = np.array([[parse(u["raw"],size) for u in x] for x in values])
            gen = sum(ABC[truth[i,j]]==actual[i,j] for i,j in np.ndindex(2,2))
            return t,gen
        for arm in ("mean","both"):
            x,a = stats(r if arm=="mean" else n,arm)
            for train in ("state","change"):
                key = arm+"."+train
                y,b1 = stats(n,key)
                tests = {k:mark(z,truth) for k,z in mix(x,y).items()}
                assert tests["both"]==mark(y,truth)
                outcomes[key] = dict(tests=tests,old=int(a),new=int(b1))
        items.append((d,outcomes))
    assert len(items)==105
    return items,h


def evaluate(data):
    replay,parts = [],[]
    for group in ("all",*LIMIT):
        g = [(d,x) for d,x in data if group in ("all",d["task"])]
        if not g:
            continue
        ix = bootstrap([d["task"]+"/"+d["source"] for d,x in g])
        for k in g[0][1]:
            seq = [x[k] for d,x in g]
            meta = dict(task=group,arm=k,n=len(g))
            for v in ("base","offset","difference","both"):
                t = [r["tests"][v] for r in seq]
                replay.append(dict(**meta,route=v,**{u:sum(q[u] for q in t) for u in t[0]},
                       generated=sum(r["old" if v=="base" else "new"] for r in seq) if v in ("base","both") else ""))
            for name in ("hit","four","two","one"):
                base,c,z,end = [np.array([r["tests"][v][name] for r in seq])
                                for v in ("base","offset","difference","both")]
                a,b = (c-base+end-z)/2,(z-base+end-c)/2
                assert np.array_equal(a+b,end-base)
                for label,value in (("total",end-base),("offset",a),("difference",b),("interaction",end-z-c+base)):
                    lo,hi = np.percentile(value[ix].sum(1),[2.5,97.5])
                    parts.append(dict(**meta,measure=name,component=label,value=value.sum(),lo=lo,hi=hi,
                                     up=(value>0).sum(),down=(value<0).sum()))
    return replay,parts


def main():
    ids = parents()
    data,h = get(ids)
    records,parts = evaluate(data)
    table("replay.csv",records)
    table("parts.csv",parts)
    dump_metrics([metric("paired changes "+h["model"],"mmad",q["arm"],"response contribution",q["value"],
                         "strict options","parts.csv") for q in parts if q["task"]=="all" and
                         q["component"]=="difference" and q["measure"]=="hit"])
    save("summary.json",dict(inputs=ids,model=h["model"],n=len(data),
         definition="strict candidate top, ties lose, generated only on unmodified endpoints",
         assignment="average marginal over two orders of substituting pair-common and signed half-difference scores"))


if __name__=="__main__":
    main()
