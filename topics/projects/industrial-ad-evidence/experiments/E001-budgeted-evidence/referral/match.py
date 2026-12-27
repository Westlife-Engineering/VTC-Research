"""RF05. One-to-one matching from free reports. A tie leaves both fields blank."""
import sys
import numpy as np
from common import expired,save
from referral.panel import MODES,joint,which
from referral.score import WIDTHS,bits,collect,groups,load
from referral.choice import choice_block,rebox
from scorecard import parents,read,table

SOURCES=tuple(m for m in MODES if m!="side")


def assignment(a,b):
    # Work in left vs right scores, before using targets or the arrangement of items.
    delta=(a[0]-a[1])-(b[0]-b[1])
    return (-1,-1) if delta==0 else (int(delta<0),int(delta>0))


def pairwise(layouts,width,mode):
    result=[]
    for flip,p in enumerate(layouts):
        scores=[p["arms"][width]["answers"][p["route"][mode+str(i)]]["scores"] for i in (0,1)]
        use=assignment(*scores)
        result.append([dict(choice=x,hit=int(x==(i^flip)),valid=int(x>=0)) for i,x in enumerate(use)])
    return result


def record(d,raw,note,two):
    r={}
    for x,y,z in zip(raw["layouts"],note["layouts"],two["layouts"],strict=True):
        assert x["canvas"]==y["canvas"]==z["canvas"]
        for w in WIDTHS:
            for k in ("content","indices","n"):
                assert x["arms"][w][k]==y["arms"][w][k]==z["arms"][w][k]
    r["box"]=collect(d,raw)
    r["groups"]=groups(d)
    r["same"]={m:d["items"][0]["notes"][m]==d["items"][1]["notes"][m] for m in SOURCES}
    for w in WIDTHS:
        for m in SOURCES:
            for use,f in (("single",note),("together",two)):
                for kind,fn in (("word",choice_block),("match",pairwise)):
                    k=(w,m,use,kind)
                    pick=fn(f["layouts"],w,m)
                    if kind=="match":
                        for a,b in pick:
                            assert (a["valid"] and b["valid"] and a["choice"]!=b["choice"]) or \
                                   (not a["valid"] and not b["valid"])
                            if r["same"][m]:
                                assert not a["valid"]
                    r[k]=pick
                    for bw in WIDTHS:
                        r[k,bw]=rebox(d,raw["layouts"],pick,bw)
    return r


def summarize(g,sub):
    for w in WIDTHS:
        for m in SOURCES:
            for use in ("single","together"):
                for kind in ("word","match"):
                    k=(w,m,use,kind)
                    scores=[a[k] for a in sub]
                    base=[a[w,m,"single","word"] for a in sub]
                    def hit(xs,key="hit",unit="reply"):
                        return np.concatenate([bits(bl,key,unit) for bl in xs])
                    x,y=hit(base,unit="layout"),hit(scores,unit="layout")
                    singles=hit(scores)
                    similar=hit(scores,"valid")
                    row=dict(group=g,source=m,reader=w,context=use,decoder=kind,
                        scenes=len(sub),layouts=len(x),same=sum(a["same"][m] for a in sub),
                        n=len(singles),valid=sum(similar),hit=sum(singles),correct=sum(y),
                        absent=len(y)-sum(hit(scores,"valid","layout")),both_orders=sum(hit(scores,unit="scene")),
                        gain=sum(y>x),loss=sum(y<x))
                    for bw in WIDTHS:
                        boxes=[a[k,bw] for a in sub]
                        direct=[a["box"][m,bw] for a in sub]
                        u,v=hit(direct),hit(boxes)
                        row.update({bw+"_"+t:num for t,num in dict(
                            center=sum(v),gain=sum(v>u),loss=sum(v<u),overlap50=sum(hit(boxes,"half")),
                            both=sum(hit(boxes,unit="layout")),all=sum(hit(boxes,unit="scene"))).items()})
                    yield row


def main():
    ids=parents()
    part=sys.argv[1]
    n=1 if part=="pilot" else 2
    a=load(ids[:n+1],part)
    b=load([ids[0],ids[n+1]],part,which,"which.jsonl")
    c=load([ids[0],ids[n+2]],part,joint,"joint.jsonl")
    t,u=(read(ids[k]) for k in (n+1,n+2))
    assert t["cap"]==u["cap"]==1 and t["labels"]==u["labels"]
    rs=[]
    for (d,x),(e,y),(f,z) in zip(a,b,c,strict=True):
        expired()
        assert d==e==f
        rs.append(record(d,x,y,z))
    rows=[]
    for g in sorted({g for z in rs for g in z["groups"]}):
        sub=[z for z in rs if g in z["groups"]]
        rows.extend(summarize(g,sub))
    table("matching.csv",rows)
    save("summary.json",dict(inputs=ids,n=len(rs),part=part,all=len([r for r in rows if r["group"]=="all"])))


if __name__=="__main__":
    main()
