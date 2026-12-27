"""PX02. Which assignment preserves an image preference after changing the answer order?"""
from collections import defaultdict
import numpy as np
from common import parent_file,read_jsonl,save,sha
from identical.freeze import restore
from latejoin.rebind import KEYS,ROUTES,name
from latejoin.score import pair,rows
from scorecard import parents,read,table


def bridges(model,groups):
    for a,w,b in ROUTES:
        # Magnitude relative to the matched-background update, not the full contribution.
        def vectors(t):
            return np.stack([z[t]["g"] for z in groups])
        base = vectors("mean" if b=="M" else "none")
        own = vectors("own.both."+b)-base
        x = vectors(name(a,w,b))-base
        src = own if a=="own" else own[:,::-1]
        explained = (x*src).sum()/(src**2).sum()
        errp,errn = np.abs(x-src).mean(1),np.abs(x+src).mean(1)
        yield dict(model=model,alignment=a,what=w,background=b,pairs=len(x),abs_update=np.abs(x).mean(),
            own_update=np.abs(src).mean(),scale=explained,positive_mae=errp.mean(),negative_mae=errn.mean(),
            closer_same=np.sum(errp<errn),closer_reverse=np.sum(errp>errn),ties=np.sum(errn==errp))


def changes(model,parts):
    grid=[("content."+t+"."+u,"letter."+t+"."+u) for t in ("both","k","v") for u in ("0","M")]
    grid.extend([("content.both.0","own.both.0"),("content.both.0","content.copy.0"),
                 ("content.both.0","content.raw.0"),("content.both.M","mean"),("content.k.0","content.v.0")])
    idx = np.random.default_rng(16128).integers(len(parts),size=(4096,len(parts)))
    for a,b in grid:
        for t in ("hits","mae","same","four","abs_d","d"):
            den = 4 if t in ("hits","same") else 1
            v = np.array([(z[a][t]-z[b][t])/den for z in parts])
            l,h = np.quantile(v[idx].mean(axis=1),[.025,.975])
            yield dict(model=model,a=a,b=b,measure=t,pairs=len(parts),
                       delta=v.mean(),greater=sum(v>0),lower=sum(v<0),lo=l,hi=h)


def main():
    ids=parents()
    data=restore(ids[0],"pilot")
    assert len(data)==24
    quality,transport,contrast,audit=[],[],[],[]
    for model,rid in zip(("7B","LLaVA7"),ids[1:3],strict=True):
        h=read(rid)
        p=parent_file(rid,"join.jsonl")
        assert h["inputs"][0]==ids[0] and h["model"]==model and tuple(h["arms"])==KEYS
        assert h["n"]==24 and h["part"]=="pilot" and sha(p.read_bytes())==h["digest"]
        groups,checks=defaultdict(list),defaultdict(list)
        for (d,_),item in zip(data,read_jsonl(p),strict=True):
            per=pair(d,item,h["tokens"],KEYS)
            for g in ("all","abnormal" if d["task"] not in ("analysis","object") else "normal",d["task"]):
                groups[g].append(per)
            for row in item["cases"]:
                for k,v in row["checks"].items():
                    checks[k].append(v)
        assert len(groups["normal"])==8 and len(groups["abnormal"])==16
        transport.extend(bridges(model,groups["all"]))
        contrast.extend(changes(model,groups["all"]))
        for g,z in groups.items():
            quality.extend(rows(model,g,z,KEYS))
        for a,v in checks.items():
            assert len(v)==48
            audit.append(dict(model=model,control=a,n=2*len(v),same=sum(z["same"] for z in v),
                              peak=max(z["max_error"] for z in v)))
    for f,t in (("quality",quality),("assignment",transport),("effects",contrast),("audit",audit)):
        table(f+".csv",t)
    save("summary.json",dict(inputs=ids,n=len(data),arms=KEYS))


if __name__=="__main__":
    main()
