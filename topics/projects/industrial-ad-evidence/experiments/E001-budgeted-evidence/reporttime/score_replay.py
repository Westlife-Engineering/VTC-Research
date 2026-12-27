"""PJ03a. Compare same-prefix cross-image contrasts with actual next tokens."""
from collections import defaultdict
from itertools import product
from statistics import mean
from common import parent_file,read_jsonl,save
from scorecard import parents,read,table

def main():
    ids=parents()
    h=read(ids[0])
    source=h["inputs"][0]
    free=read(source)
    base=free["inputs"][0]
    old={r["ticket"]:r for r in read_jsonl(parent_file(source,"outputs.jsonl"))}
    gold={r["ticket"]:r for r in read_jsonl(parent_file(read(base)["inputs"][0],"labels.jsonl")) if not r["order"]}
    rows=read_jsonl(parent_file(ids[0],"prefixes.jsonl"))
    arms=("full","mean")
    assert set(old)==set(gold) and h["access"]==["all","off","first","previous","target"]
    assert len(rows)==48 and {(r["items"][r["index"]],r["origin"]) for r in rows}==set(product(gold,arms))
    values=defaultdict(list)
    for r in rows:
        a,b=r["items"]
        assert gold[a]["category"]==gold[b]["category"] and gold[a]["defect"]==gold[b]["defect"]
        assert gold[a]["where"]==0 and gold[b]["where"]==1
        n=r["note"]
        if not n:
            continue
        idx=r["index"]
        src=r["origin"]
        key=r["items"][idx]
        z=old[key]["arms"][src]["answers"]["last_all"]
        assert z["raw"].startswith(n["prefix"]) and z["tokens"][n["n"]]==n["actual"]
        for arm,u in r["results"].items():
            assert len(u["pair"])==len(u["best"])==10
            for j,window in enumerate(h["access"]):
                p,q=u["pair"][j],u["pair"][j+5]
                correct=[u["best"][j+5*k]==n["words"][k] for k in range(2)]
                values[src,arm,window].append(dict(ticket=key,pair=a,axis=gold[key]["axis"],leak=n["leak"],
                    delta=(p[0]-p[1]+q[1]-q[0])/2,hit=correct[idx],other=correct[1-idx],joint=all(correct),
                    prefer=p[0]>p[1] and q[1]>q[0],same=u["best"][j+5*idx]==n["actual"],length=n["n"]))
    scores=[]
    for (src,arm,window),all_ in values.items():
        for axis in ("all","x","y","clean"):
            g=[x for x in all_ if axis in ("all",x["axis"]) or axis=="clean" and not x["leak"]]
            if not g:
                continue
            scores.append(dict(src=src,arm=arm,window=window,subset=axis,n=len(g),
                pairs=len({x["pair"] for x in g}),tokens=mean(x["length"] for x in g),direction=sum(x["delta"]>0 for x in g),
                separation=mean(x["delta"] for x in g),**{k:sum(x[k] for x in g) for k in ("joint","prefer","same","hit","other","leak")}))
    moves=[]
    for src,arm in product(arms,repeat=2):
        for a,b in (("off","all"),("off","target"),("first","target"),("previous","target"),("target","all")):
            x,y=values[src,arm,a],values[src,arm,b]
            assert x and [t["ticket"] for t in x]==[t["ticket"] for t in y]
            pairs=defaultdict(list)
            for i,j in zip(x,y):
                pairs[i["pair"]].append(j["delta"]-i["delta"])
            moves.append(dict(src=src,arm=arm,start=a,end=b,n=len(x),pairs=len(pairs),
                plus=sum(sum(v)>0 for v in pairs.values()),minus=sum(sum(v)<0 for v in pairs.values()),
                gain=sum(j["joint"] and not i["joint"] for i,j in zip(x,y)),
                loss=sum(i["joint"] and not j["joint"] for i,j in zip(x,y))))
    table("replay.csv",scores)
    table("change.csv",moves)
    save("summary.json",dict(inputs=ids,allrows=[u for u in scores if u["subset"]=="all"],changes=moves))

if __name__=="__main__":
    main()
