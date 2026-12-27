"""NW01. Score NO unchanged. Controls test same math under different kernels or order."""
import numpy as np

from common import parent_file,read_jsonl,save
from fruitqa.design import KEYS,WORDS,parse
from fruitqa.score import collect,measures,matched
from kvreduce.score import compare
from scorecard import parents,read,table,metric,dump_metrics


def contrasts(h):
    assert h["sources"]==["full","repeat"]
    modes=h["modes"]
    assert set(modes)=={"intact","joint","k","kv","v","diagonal","across","down"}
    methods=[s+"."+m for s in h["sources"] for m in modes]
    pairs=[(s+".intact",s+"."+m) for s in h["sources"] for m in modes if m!="intact"]
    pairs += [(s+"."+m,s+"."+n) for s in h["sources"] for m,n in
              (("k","kv"),("v","kv"),("v","diagonal"),("across","down"))]
    return methods,pairs


def check_info(data,prior,methods):
    checks={}
    for x,y in zip(data,prior,strict=True):
        for s in ("full","repeat"):
            assert x["hashes"][s]==y["details"][s]["prefix_hash"]
            for k,a,b in (("joint",x["answers"][s+".intact"],x["answers"][s+".joint"]),
                          ("avg",x["answers"][s+".k"],x["answers"][s+".kv"]),
                          ("nr",y["answers"][s],x["answers"][s+".intact"])):
                key=s+"."+k
                z=x["checks"][key]
                assert z["n"]==len(a)==len(b) and 0<=z["seq"]<=z["first"]<=len(a)
                scores=np.array([np.subtract(u["scores"],v["scores"]) for u,v in zip(a,b)])
                assert np.max(np.abs(scores))==z["max_error"]
                assert sum(u["tokens"]==v["tokens"] for u,v in zip(a,b))==z["seq"]
                checks.setdefault(key,[]).append(z)
        assert set(x["answers"])==set(methods)
    return [dict(check=k,images=len(z),n=sum(t["n"] for t in z),seq=sum(t["seq"] for t in z),
                 first=sum(t["first"] for t in z),max_error=max(t["max_error"] for t in z))
            for k,z in checks.items()]


def main():
    ids=parents()
    panel,raw,nr,nw=ids[:4]
    data,base=collect(panel,raw)
    h=read(nw)
    assert h["inputs"][:2]==[raw,nr] and h["model"]==base["model"]=="7B" and h["panel"]==panel
    assert h["keys"]==list(KEYS) and h["words"]==list(WORDS) and h["tokens"]==base["tokens"]
    methods,pairs=contrasts(h)
    tests,prior=(read_jsonl(parent_file(x,"answers.jsonl")) for x in (nw,nr))
    checks=check_info(tests,prior,methods)
    for r,z,t in zip(data,tests,prior,strict=True):
        assert r["ticket"]==z["ticket"]==t["ticket"]
        for name,out in z["answers"].items():
            assert all(len(v["scores"])==len(WORDS) and 0<len(v["tokens"])<=h["cap"] for v in out)
            r["raw"][name]=dict(zip(KEYS,out,strict=True))
            r["answers"][name]={q:parse(q,v["raw"]) for q,v in r["raw"][name].items()}
    rows,qs,moves=measures(data,methods,pairs)
    drift=[r for k,v in pairs for r in compare(data,k,v)]
    swapped=matched(data,methods,pairs)
    for name,values in (("counts",rows),("checks",checks),("components",qs),("moves",moves),
                        ("drift",drift),("matched",swapped)):
        table(name+".csv",values)
    dump_metrics([metric("binding NO 7B","mmad",r["arm"],"answer",r["hit"],"correct","counts.csv")
                  for r in rows if r["group"]=="all"])
    save("summary.json",dict(inputs=ids,panel=panel,n=len(data),model=h["model"],methods=methods))


if __name__=="__main__":
    main()
