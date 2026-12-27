"""PX01. Cache carriers vs visual access sites. Pair bootstrap keeps both orders and both images."""
from collections import defaultdict
import numpy as np

from common import parent_file,read_jsonl,save,sha
from identical.freeze import restore
from latejoin.bridge import KEYS
from latejoin.score import pair,rows
from scorecard import parents,read,table


def effects(model,parts):
    rows = np.random.default_rng(8931).integers(len(parts),size=(4096,len(parts)))
    # Same number of positions unless explicitly comparing to the background.
    comparisons = [
        ("lex","newline"), ("full.newline.0","full.lex.0"), ("full.newline.M","full.lex.M"),
        ("lex.newline.0","lex.lex.0"), ("newline.lex.0","lex.newline.0"),
        ("full.except_lex.0","full.except_newline.0"),("lex.except_lex.0","lex.except_newline.0"),
        ("full.newline.0","full.label.0"), ("full.newline.0","full.after.0"),
        ("full.newline.M","mean"), ("lex.newline.0","none"), ("full.all.0","none"),
        ("lex.newline.0","newline.newline.0"),("full.newline.0","lex.newline.0")]
    for a,b in comparisons:
        for t in ("hits","mae","same","four","abs_d","d"):
            den = 4 if t in ("hits","same") else 1
            v = np.array([(z[a][t]-z[b][t])/den for z in parts])
            l,h = np.quantile(v[rows].mean(axis=1),[.025,.975])
            yield dict(model=model,a=a,b=b,measure=t,pairs=len(parts),better_if_greater=t!="mae",
                       delta=v.mean(),greater=sum(v>0),lower=sum(v<0),lo=l,hi=h)


def main():
    ids = parents()
    data = restore(ids[0],"pilot")
    assert len(data)==24
    quality,changes,audit = [],[],[]
    for model,rid in zip(("7B","LLaVA7"),ids[1:3],strict=True):
        h = read(rid)
        p = parent_file(rid,"join.jsonl")
        assert h["inputs"][0]==ids[0] and h["model"]==model and tuple(h["arms"])==KEYS
        assert h["n"]==24 and h["part"]=="pilot" and sha(p.read_bytes())==h["digest"]
        groups,checks = defaultdict(list),defaultdict(list)
        for (d,_),item in zip(data,read_jsonl(p),strict=True):
            per = pair(d,item,h["tokens"],KEYS)
            for group in ("all","abnormal" if d["task"] not in ("analysis","object") else "normal",d["task"]):
                groups[group].append(per)
            for c in item["cases"]:
                for k,v in c["checks"].items():
                    checks[k].append(v)
        assert len(groups["normal"])==8 and len(groups["abnormal"])==16
        changes.extend(effects(model,groups["all"]))
        for g,parts in groups.items():
            quality.extend(rows(model,g,parts,KEYS))
        for a,v in checks.items():
            assert len(v)==48
            audit.append(dict(model=model,control=a,n=2*len(v),same=sum(z["same"] for z in v),
                              peak=max(z["max_error"] for z in v)))
    for f,t in (("quality",quality),("effects",changes),("audit",audit)):
        table(f+".csv",t)
    save("summary.json",dict(inputs=ids,n=len(data),arms=KEYS))


if __name__=="__main__":
    main()
