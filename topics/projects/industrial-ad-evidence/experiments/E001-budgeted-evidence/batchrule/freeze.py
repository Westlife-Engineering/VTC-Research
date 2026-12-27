"""OU00. The designated example photos and evaluation queries are disjoint within the OC00 development panel."""
from collections import Counter
from common import expired,save,sha,parent_file,read_jsonl
from locofields.freeze import dump
from scorecard import parents,read,table
from slotqa.design import panel,STATES
from temporalqa.freeze import restore,image
from batchrule.design import COLORS,FACTORS,KINDS,PRESENT,controls,dialog,evidence


def build(atlas,verified):
    assert read(verified)["inputs"][0]==atlas
    codes = restore(verified,"labels")
    src = {r["ticket"]:r for r in panel(atlas)}
    assert set(src)=={g["ticket"] for g in codes} and len(codes)==60
    samples,demos,flags,summary = [],{},[],[]
    for c in COLORS:
        demos[c] = {}
        for w in STATES:
            group = sorted(d["ticket"] for d in codes if d["color"]==c and d["slots"]==w)
            assert len(group)>=3
            demos[c][w] = src[group[0]]
            for i,k in enumerate(group[1:]):
                d = COLORS[(COLORS.index(c)+1)%3]
                split = "pilot" if not i else "rest"
                samples.append(dict(**src[k],demo=d,split=split))
                flags.append(dict(ticket=k,color=c,state=w,split=split))
            summary.append(dict(color=c,state=w,n=len(group),example=int(w!="TF"),reserved=int(w=="TF"),
                              pilot=1,rest=len(group)-2,needs_flip=int(w in PRESENT)))
    assert len(samples)==45 and len({r["ticket"] for r in samples})==45
    assert Counter(x["state"] for x in flags)==Counter({k:9 for k in STATES})
    assert {r["ticket"] for r in samples}.isdisjoint({d["ticket"] for g in demos.values() for d in g.values()})
    key = lambda x:x["ticket"]
    return sorted(samples,key=key),sorted(flags,key=key),demos,summary


def textrows():
    return [dict(uid=sha(r["body"].encode()),**r) for r in controls()]


def retrieve(uid):
    h = read(uid)
    assert h["n"]==45 and h["variants"]==list(KINDS)
    data,flags,demos,_ = build(*h["inputs"][:2])
    assert h["demos"]==demos
    for k,v in (("queries",data),("labels",flags),("text",textrows())):
        p = parent_file(uid,k+".jsonl")
        assert sha(p.read_bytes())==h[k] and read_jsonl(p)==v
    return data,flags,demos


def main():
    ids = parents()
    data,flags,demos,summary = build(*ids[:2])
    for r in panel(ids[0]):
        expired()
        assert image(r).size==(392,392)
    rows = textrows()
    assert len(rows)==384
    for r,j,t,o in FACTORS:
        a,b = evidence(r,j,t,o),evidence(1-r,j,t,o)
        assert all(k==l and y==z and (s!=u)==(k=="pivot") for (k,s,y),(l,u,z) in zip(a,b,strict=True))
        assert dialog(r,j,t,o)==dialog(1-r,j,t,o)
        assert dialog(r,j,t,o,mode="rule")==dialog(1-r,j,t,o,mode="rule")
    table("inventory.csv",summary)
    table("words.csv",[dict(arm=k,task=m,rows=len(g),unique=len({u["uid"] for u in g}))
         for k in KINDS for m in ("rule","code") if (g:=[r for r in rows if r["arm"]==k and r["task"]==m])])
    save("summary.json",dict(inputs=ids,n=len(data),demos=demos,variants=KINDS,
        queries=dump("queries",data),labels=dump("labels",flags),text=dump("text",rows)))


if __name__=="__main__":
    main()
