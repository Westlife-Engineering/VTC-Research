"""RF06. Remap tile predictions to the exact canvas. Do not consult truth when choosing the tile."""
import sys
import numpy as np
from common import expired,parent_file,read_jsonl,save,sha
from referral.panel import which
from referral.choice import choice_block
from referral.match import pairwise
from referral.score import bits,collect,evaluate_one,groups,load,place
from scorecard import parents,read,table


VARIANTS={"full":576,"mean":144,"global":144,"local":144,"repeat":144,"coarse":36,"fresh":144}
ROUTES=("given","single","singleWide","paired","pairedWide","pairedShort","pairedClass","matchedPeer")


def detail(ids,raw,part):
    result={}
    for uid in ids:
        h=read(uid)
        if h.get("part")!=part or h.get("calls",0)!=9*h.get("n",0):
            continue
        p=parent_file(uid,"detail.jsonl")
        assert sha(p.read_bytes())==h["digest"] and len(h["checks"])==5
        assert h["model"]=="7B" and h["checks"][0]["native"]
        rows=read_jsonl(p)
        expected=raw if h["shard"]=="all" else raw[int(h["shard"])::2]
        assert len(expected)==h["n"]
        for (d,orig),m in zip(expected,rows,strict=True):
            assert d["uid"]==m["uid"] and d["uid"] not in result
            for j,(b,y) in enumerate(zip(orig["layouts"],m["layouts"],strict=True)):
                assert b["canvas"]==y["canvas"] and j==y["flip"]
                assert b["arms"]["full"]["content"]==y["full"]
                arms=y["arms"]
                assert arms["local"]["content"]==arms["global"]["content"]
                assert arms["global"]["templates"]==[b["templates"][b["route"]["side"+str(i)]] for i in (0,1)]
                assert all(arms[t]["templates"]==arms["fresh"]["templates"] for t in ("local","repeat","coarse"))
                assert all(a["n"]==VARIANTS[k] for k,a in arms.items())
                assert arms["fresh"]==m["layouts"][0]["arms"]["fresh"]
            result[d["uid"]]=m
    assert len(result)==len(raw)
    return result


def read_box(original,zoom,b,name,chosen):
    if chosen<0:
        return dict(raw="",tokens=[],stop="empty"),None
    target=chosen^b
    if name in ("full","mean"):
        k=original["route"]["side"+str(target)]
        return original["arms"][name]["answers"][k],None
    return zoom["arms"][name]["answers"][target],None if name=="global" else chosen


def compose(d,raw,details,chooser):
    orig=collect(d,raw)
    decisions={
        "given":[[dict(choice=i^b) for i in (0,1)] for b in (0,1)],
        "single":choice_block(chooser,"mean","own.F"),
        "singleWide":choice_block(chooser,"full","own.F"),
        "paired":pairwise(chooser,"mean","own.F"),
        "pairedWide":pairwise(chooser,"full","own.F"),
        "pairedShort":pairwise(chooser,"mean","own.M"),
        "pairedClass":pairwise(chooser,"mean","name"),
        "matchedPeer":pairwise(chooser,"mean","peer.F")}
    assert tuple(decisions)==ROUTES
    result={"groups":groups(d),"direct":orig["own.F","full"]}
    for k in ROUTES:
        for name in VARIANTS:
            pairs=[]
            for b,(x,y) in enumerate(zip(raw["layouts"],details["layouts"],strict=True)):
                pars=[read_box(x,y,b,name,u["choice"]) for u in decisions[k][b]]
                truth=[place(d["items"][s^b]["boxes"],s) for s in (0,1)]
                line=[evaluate_one(a,truth,i^b,t) for i,(a,t) in enumerate(pars)]
                for i,r in enumerate(line):
                    r["selected"]=int(decisions[k][b][i]["choice"]==(i^b))
                    if name in ("fresh","local","repeat","coarse"):
                        assert r["hit"]<=r["panel"]<=r["selected"]
                pairs.append(line)
            result[k,name]=pairs
    return result


def totals(g,rows,route):
    def stat(blocks,key="hit",unit="reply"):
        return np.concatenate([bits(bl,key,unit) for bl in blocks])
    direct=stat([z["direct"] for z in rows])
    by={t:stat([z[route,t] for z in rows]) for t in VARIANTS}
    for name,n in VARIANTS.items():
        blocks=[z[route,name] for z in rows]
        x=by[name]
        rec=[item for bl in blocks for line in bl for item in line]
        fields={}
        for ref,base in (("direct",direct),("full",by["full"]),("mean",by["mean"]),("repeat",by["repeat"]),("local",by["local"])):
            fields["gain_"+ref]=(x>base).sum()
            fields["loss_"+ref]=(x<base).sum()
        yield dict(group=g,route=route,box=name,first_rows=0 if route=="given" else
            576 if route.endswith("Wide") else 144,second_rows=n,replies=len(rec),
            **{k:sum(t[k] for t in rec) for k in ("valid","selected","panel","hit","wrong","half","tokens")},
            iou=np.mean([t["iou"] for t in rec]),**{u:sum(stat(blocks,unit=u)) for u in ("layout","target","scene")},
            **fields)


def main():
    ids=parents()
    part=sys.argv[1]
    n=1 if part=="pilot" else 2
    data=load(ids[:n+1],part)
    choices=load([ids[0],ids[n+1]],part,which,"which.jsonl")
    zoom=detail(ids[n+2:],data,part)
    records=[]
    for (d,m),(c,s) in zip(data,choices,strict=True):
        expired()
        assert c==d
        records.append(compose(d,m,zoom[d["uid"]],s["layouts"]))
    rows=[]
    for g in sorted({g for z in records for g in z["groups"]}):
        sub=[z for z in records if g in z["groups"]]
        for route in ROUTES if g=="all" else ("given","single","paired"):
            rows.extend(totals(g,sub,route))
    table("detail.csv",rows)
    audit=[dict(scenes=len(data),layout_checks=2*len(data),pixel_checks=4*len(data),
        repaired=sum(bool(p["repair"]) for t in zoom.values() for p in t["layouts"]),
        fixed_crop=sum(bool(q) for t in zoom.values() for q in t["crop_repairs"]))]
    table("audit.csv",audit)
    save("summary.json",dict(inputs=ids,n=len(data),part=part,audit=audit))


if __name__=="__main__":
    main()
