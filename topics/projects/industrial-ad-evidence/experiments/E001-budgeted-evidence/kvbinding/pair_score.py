"""Audit the half-size cache. Compare to both original and pre-averaged NR endpoints."""
import sys
import numpy as np

from common import parent_file,read_jsonl,save
from fruitqa.design import KEYS,WORDS,parse
from fruitqa.score import collect,measures,matched
from kvreduce.score import compare
from scorecard import parents,read,table,metric,dump_metrics


MODES=("across","down","diagonal","random","key","value","product","mixed")
ARMS=("full","full.weight",*MODES,"product.raw")
EXTRA=("mean","post","rep.weight")
METHODS=ARMS+EXTRA
PAIRS=[("full",m) for m in METHODS[1:]]+[(m,"product") for m in METHODS[1:] if m!="product"]


def records(nw,nr,h,tag):
    assert h["modes"]==list(ARMS) and h["sources"]==["full"] and h["model"]=="7B"
    prior,tests=(read_jsonl(parent_file(x,"answers.jsonl")) for x in (nr,nw))
    shape,checks={},{}
    hist={m:np.zeros(3,dtype=np.int64) for m in MODES}
    for y,z in zip(prior,tests,strict=True):
        assert y[tag]==z[tag] and z["hashes"]["full"]==y["details"]["full"]["prefix_hash"]
        assert tuple(z["answers"])==ARMS
        for a in ("full","full.weight"):
            assert y["answers"][a]==z["answers"][a]
        for a,t in z["checks"].items():
            assert t["n"]==len(z["answers"]["full"]) and 0<=t["seq"]<=t["first"]<=t["n"]
            checks.setdefault(a,[]).append(t)
        assert set(z["checks"])=={"full","full.weight","twice"}
        for m in MODES:
            v=z["groups"][m]
            assert sum(v)>0 and sum(v)==sum(z["groups"]["across"])
            if m in MODES[:3]:
                assert v[MODES.index(m)]==sum(v)
            hist[m]+=v
        for arm in ARMS:
            d=z["details"][arm]
            assert d==shape.setdefault(arm,d)
            w={"full":196,"full.weight":49}.get(arm,98)
            assert d["k"]==w and d["all_bytes"]==d["storage"] and d["buffers"]==2*d["layers"]
            assert d["visual_bytes"]*196==w*z["details"]["full"]["visual_bytes"]
        for m in EXTRA:
            z["answers"][m]=y["answers"][m]
    table("checks.csv",[dict(check=m,n=sum(t["n"] for t in a),seq=sum(t["seq"] for t in a),
                            first=sum(t["first"] for t in a),max_error=max(t["max_error"] for t in a))
                        for m,a in checks.items()])
    table("storage.csv",[dict(arm=k,**v) for k,v in shape.items()])
    table("directions.csv",[dict(arm=k,across=v[0],down=v[1],diagonal=v[2],n=v.sum()) for k,v in hist.items()])
    return tests


def no(ids):
    panel,raw,nr,nw=ids[:4]
    data,base=collect(panel,raw)
    h=read(nw)
    assert h["inputs"][:2]==[raw,nr] and h["model"]==base["model"] and h["panel"]==panel
    assert h["keys"]==list(KEYS) and h["words"]==list(WORDS) and h["tokens"]==base["tokens"]
    tests=records(nw,nr,h,"ticket")
    for r,z in zip(data,tests,strict=True):
        assert r["ticket"]==z["ticket"]
        for name,out in z["answers"].items():
            assert all(len(v["scores"])==len(WORDS) and 0<len(v["tokens"])<=h["cap"] for v in out)
            r["raw"][name]=dict(zip(KEYS,out,strict=True))
            r["answers"][name]={q:parse(q,v["raw"]) for q,v in r["raw"][name].items()}
    rows,qs,moves=measures(data,METHODS,PAIRS)
    drift=[r for k,v in PAIRS for r in compare(data,k,v)]
    for name,values in (("counts",rows),("components",qs),("moves",moves),
                        ("drift",drift),("matched",matched(data,METHODS,()))):
        table(name+".csv",values)
    dump_metrics([metric("paired NO 7B","mmad",r["arm"],"answer",r["hit"],"correct","counts.csv")
                  for r in rows if r["group"]=="all"])
    save("summary.json",dict(inputs=ids,panel=panel,n=len(data),model=h["model"],methods=METHODS))


if __name__=="__main__":
    assert sys.argv[1:]==["NO"]
    no(parents())
