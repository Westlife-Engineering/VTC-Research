"""NO02. All endpoints replay NO01. Keep relative discrimination separate from actual numeric answers."""
from collections import Counter
import numpy as np

from common import parent_file,read_jsonl,save
from fruitqa.score import collect,measures,matched
from fruitqa.design import KEYS,parse
from scorecard import table,parents,read,metric,dump_metrics

ARMS = ("mean","post","visual","both","corner","repeat","reorder","raster")
PAIRS = (("mean","post"),("mean","visual"),("mean","both"),("mean","corner"),
         ("mean","repeat"),("repeat","reorder"),("reorder","raster"),("mean","raster"),
         ("raster","full"),("both","repeat"),("both","raster"))


def assemble(ids):
    panel,raw,score,new = ids[:4]
    data,h = collect(panel,raw)
    check = read(score)
    assert check["inputs"][:2]==ids[:2] and check["model"]==h["model"]
    m = read(new)
    assert m["inputs"][0]==raw and m["panel"]==panel and m["model"]==h["model"]
    assert m["methods"]==list(ARMS) and m["keys"]==list(KEYS) and m["tokens"]==h["tokens"]
    assert len(m["checks"])==15 and m["calls"]==8*len(data)+1
    top = [i for i in range(196) if i%2==0 and (i//14)%2==0]
    coords = dict(mean=top,post=top,visual=top,both=top,corner=[i+15 for i in top],
                  repeat=[a for a in top for _ in range(4)],
                  reorder=[(i//28)*28+2*((i%14)//2) for i in range(196)],raster=list(range(196)))
    assert Counter(coords["repeat"])==Counter(coords["reorder"])
    a = read_jsonl(parent_file(raw,"read.jsonl"))
    b = read_jsonl(parent_file(new,"mass.jsonl"))
    for d,x,y in zip(data,a,b,strict=True):
        assert d["ticket"]==x["ticket"]==y["ticket"]
        assert all(y["arms"][k]==x["arms"][k] for k in ("mean","raster"))
        for k in ARMS:
            study = y["arms"][k]
            assert study["selected"]==coords[k]
            assert study["templates"]==x["arms"]["mean"]["templates"]
            if len(coords[k])==49:
                assert study["content"]==x["arms"]["mean"]["content"]
            if k=="reorder":
                assert study["content"]==x["arms"]["raster"]["content"]
            if k in ("post","visual","both"):
                assert len(study["calls"])==max(len(r["tokens"]) for r in study["answers"])
            assert all(len(t["scores"])==12 and np.isfinite(t["scores"]).all() for t in study["answers"])
            raw_output = dict(zip(KEYS,study["answers"],strict=True))
            d["raw"][k] = raw_output
            d["answers"][k] = {q:parse(q,t["raw"]) for q,t in raw_output.items()}
    return data,m


def main():
    ids = parents()
    data,h = assemble(ids)
    methods = ("full",)+ARMS
    rows,questions,moves = measures(data,methods,PAIRS)
    table("counts.csv",rows)
    table("components.csv",questions)
    table("moves.csv",moves)
    table("matched.csv",matched(data,methods,[(a,b) for b,a in PAIRS]))
    dump_metrics([metric("inventory fields "+h["model"],"mmad",v["arm"],"separate counts",
                   v["singles"],"correct","counts.csv") for v in rows if v["group"]=="all"])
    save("summary.json",dict(inputs=ids,n=len(data),model=h["model"],checks=h["checks"],arms=methods))


if __name__=="__main__":
    main()
