"""Paired cue flips on the same visual input and paired visual flips for a fixed prompt."""
from itertools import product
import re

from batchcode.design import restore
from common import parent_file,read_jsonl,save
from qualitycue.layout import SIDES
from qualitycue.prompts import prompts
from scorecard import parents,read,table

KINDS = ("trust","reverse","literal","number")
BITS = (0,1)


def decode(o):
    raw = o["raw"].strip()
    return raw if o["stop"]=="eos" and re.fullmatch("[0-9]{3}",raw) else ""


def load(rid):
    h = read(rid)
    rec = read_jsonl(parent_file(rid,"runs.jsonl"))
    data = restore(h["inputs"][0])
    items = [(d,t) for _,d in data for t in d["entries"]
             if t["size"]==14 and (h["stage"]=="swap" or len(set(t["selection"]))==2)]
    assert len({r["image"] for r in rec})==len(rec)==h["n"]==(24 if h["stage"]=="swap" else 12)
    for r,(d,t) in zip(rec,items,strict=True):
        assert (r["id"],r["image"],r["goals"])==(d["id"],t["image"],[t["goals"][s] for s in SIDES])
        for a,u in r["arms"].items():
            assert len(u["selected"])==(196 if a=="full" else 49)
            assert set(u["answers"])==set(h["questions"])
    return h,rec


def label(o,goals):
    v = decode(o)
    return goals.index(v) if v in goals else (-1 if not v else -2)


def collect(rec):
    rows = {}
    for i,r in enumerate(rec):
        for f in BITS:
            answers = r["arms"]["mean"+str(f)]["answers"]
            rows[i,f] = {k:label(v,r["goals"]) for k,v in answers.items()}
    return rows


def pairs(rows,kind,order,group):
    # Reverse keeps the reference side as the one described as original.
    sub = {(i,f):a for (i,f),a in rows.items()
           if group=="all" or (a["0"]==0 and a["1"]==1)}
    out = dict(task=kind,order=order,group=group,n=len(sub))
    if kind in ("bare","neutral"):
        def key(side):
            return "bare" if kind=="bare" else "neutral"+str(order)
    else:
        def key(side):
            return f"{kind}{order}{side}"
    for sign in BITS:
        pred = [a[key(f^sign)] for (_,f),a in sub.items()]
        prefix = ("true","false")[sign]+"_"
        for keyname,c in (("fine",sum(p==f for p,(_,f) in zip(pred,sub,strict=True))),
                          ("left",pred.count(0)),("other",pred.count(-2)),("invalid",pred.count(-1))):
            out[prefix+keyname] = c
    for name,axis in (("cue",0),("visual",1)):
        if axis:
            sets = [[sub[i,f][key(s)] for f in BITS] for i,s in product(range(len(rows)//2),BITS)
                    if (i,0) in sub and (i,1) in sub and (kind not in ("bare","neutral") or not s)]
        else:
            sets = [[a[key(s)] for s in BITS] for a in sub.values()]
        out[name+"_n"] = len(sets)
        out[name+"_follow"] = sets.count([0,1])
        out[name+"_oppose"] = sets.count([1,0])
    for ref,to in (("neutral","true"),("true","false")):
        def hit(a,f,k):
            return a["neutral"+str(order) if k=="neutral" else key(f^int(k=="false"))]==f
        flips = [(hit(a,f,ref),hit(a,f,to)) for (_,f),a in sub.items()]
        out[to+"_gain"] = flips.count((False,True))
        out[to+"_loss"] = flips.count((True,False))
    return out


def main():
    pilot,cue = parents()[:2]
    p,before = load(pilot)
    c,after = load(cue)
    assert c["questions"]==prompts() and p["stage"]=="pilot" and c["stage"]=="cue"
    changes = 0
    for v,w in zip(before,after,strict=True):
        assert v["visual"]==w["visual"]
        for a,u in w["arms"].items():
            b = v["arms"][a]
            assert u["selected"]==b["selected"] and u["content"]==b["content"]
            changes+=sum(u["answers"][k]["tokens"]!=o["tokens"] for k,o in b["answers"].items())
    rows = collect(after)
    pilot_stats = []
    for name in ("full","both","mean","sample"):
        def ok(r,f,j):
            arm = name if name in ("full","both") else name+str(f)
            return decode(r["arms"][arm]["answers"][str(j)])==r["goals"][j]
        hits = [(ok(r,j,j),ok(r,1-j,j)) for r in before for j in BITS]
        pilot_stats.append(dict(name=name,n=len(hits),fine=sum(x for x,y in hits),other=sum(y for x,y in hits),
                                gain=hits.count((False,True)),loss=hits.count((True,False))))
    stats = [pairs(rows,k,o,g) for k,o,g in product(("bare","neutral",*KINDS),BITS,("all","readable"))
             if k!="bare" or not o]
    table("pilot.csv",pilot_stats)
    table("cue.csv",stats)
    lengths = dict(zip(prompts(),c["text"],strict=True))
    save("summary.json",dict(inputs=parents(),text=lengths,changed=changes,
                             invalid=sum(a==-1 for r in rows.values() for a in r.values()),
                             strict_both=sum(a["0"]==0 and a["1"]==1 for a in rows.values())))


if __name__=="__main__":
    main()
