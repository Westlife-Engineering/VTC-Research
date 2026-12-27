"""NU02. For each image compare pooled representations, candidate logits and generated answers."""
import numpy as np

from common import parent_file,read_jsonl,save
from fruitqa.design import KEYS,parse
from fruitqa.mass_score import assemble
from fruitqa.score import matched,measures
from kvreduce.multi_score import score
from kvreduce.score import compare
from learnmerge.evaluate import MODES,fitcheck
from multitask.grade import TASK,item
from multitask.panel import panel
from scorecard import parents,read,table,metric,dump_metrics

METHODS = ("full","mean","both")+MODES
PAIRS = (("full","mean"),("mean","both"))+tuple((k.split(".")[0],k) for k in MODES)


def common(ids):
    run = ids[0]
    h = read(run)
    assert h["panel"]==ids[1] and h["base"]==ids[2] and h["training"]==ids[3:7]
    assert h["methods"]==list(MODES) and h["overlap"]==0 and h["calls"]==4*h["n"]+2
    assert h["controls"]==22 if h["task"]=="fruit" else h["controls"]>=8
    fitcheck(h["training"])
    rows = read_jsonl(parent_file(run,"answers.jsonl"))
    assert len(rows)==h["n"]==len({q["key"] for q in rows})
    expected = [28*i+2*j for i in range(7) for j in range(7)]
    for row in rows:
        assert row["selected"]==expected and tuple(row["arms"])==MODES
        for k,v in row["arms"].items():
            assert row["pooled"]!=v["content"] and v["scale"]>0 and v["delta"]>0
            assert len(v["answers"])==len(row["templates"])
            for z in v["answers"]:
                assert np.isfinite(z["scores"]).all() and len(z["scores"])==len(h["tokens"])
                assert 0<len(z["tokens"])<=h["cap"]
    rowsum = []
    for k in MODES:
        rec = dict(method=k,model=h["model"],task=h["task"],part=h["part"],n=len(rows))
        for key in ("cos","scale","delta"):
            x = np.array([r["arms"][k][key] for r in rows])
            rec.update({key:float(x.mean()),key+"_min":float(x.min()),key+"_max":float(x.max())})
        rowsum.append(rec)
    table("feature.csv",rowsum)
    return h,rows


def fruit(h,rows,ids):
    data,m = assemble([ids[1],ids[7],ids[8],ids[2]])
    assert h["tokens"]==m["tokens"] and h["model"]==m["model"]
    old = read_jsonl(parent_file(ids[7],"read.jsonl"))
    for d,x,y in zip(data,old,rows,strict=True):
        assert d["ticket"]==x["ticket"]==y["key"] and x["sha256"]==y["source"]
        assert x["meta"]["392"]["native"]==y["native"]
        assert x["arms"]["mean"]["content"]==y["pooled"] and x["arms"]["mean"]["templates"]==y["templates"]
        for k in MODES:
            d["raw"][k] = dict(zip(KEYS,y["arms"][k]["answers"],strict=True))
            d["answers"][k] = {q:parse(q,a["raw"]) for q,a in d["raw"][k].items()}
    vals,details,moves = measures(data,METHODS,PAIRS)
    drift = [row for u in METHODS[1:] for row in compare(data,"full",u)]
    checks = matched(data,METHODS,tuple((v,u) for u,v in PAIRS))
    for file,items in (("counts",vals),("details",details),("moves",moves),("drift",drift),("matched",checks)):
        table(file+".csv",items)
    return [metric("learned token merge, inventory "+h["model"],"mmad",q["arm"],"hit",q["hit"],"correct","counts.csv")
             for q in vals if q["group"]=="all"]


def multi(h,rows,ids):
    original = {v["id"]:v for v in read_jsonl(parent_file(ids[2],"answers.jsonl"))}
    data = []
    assert h["model"]==read(ids[2])["model"] and read(ids[2])["tokens"]==h["tokens"]
    for r,y in zip(panel(ids[1],h["part"]),rows,strict=True):
        x = original[r["id"]]
        assert y["key"]==r["id"] and x["questions"]==[q["id"] for q in r["questions"]]
        assert x["image"]==y["source"]==r["sha256"] and x["visual"]==y["native"]
        assert x["template"]==y["templates"] and x["arms"]["mean"]["content"]==y["pooled"]
        items = []
        for i,q in enumerate(r["questions"]):
            kind = TASK[q["task"]]
            if kind=="ad":
                kind += ".bad" if r["status"]=="abnormal" else ".good"
            values = {}
            for k in METHODS:
                a = (y if k in MODES else x)["arms"][k]["answers"][i]
                z = np.array(a["scores"][:len(q["options"])])
                values[k] = dict(**item(q,a,h["tokens"]),seq=a["tokens"],logits=z-z.mean())
            items.append((kind,values))
        data.append((r["source"],r["status"],items))
    vals,moves,drift = score(data,METHODS,PAIRS,("full",))
    for file,items in (("read",vals),("moves",moves),("drift",drift)):
        table(file+".csv",items)
    return [metric("learned token merge, multi "+h["model"],"mmad",q["arm"],"hit",q["hit"],"correct","read.csv")
            for q in vals if q["task"]=="all"]


def main():
    ids = parents()
    h,rows = common(ids)
    assert h["task"] in ("fruit","multi")
    metrics = (fruit if h["task"]=="fruit" else multi)(h,rows,ids)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=ids,task=h["task"],part=h["part"],model=h["model"],n=len(rows),
                             methods=METHODS,comparisons=PAIRS,weights=h["training"],controls=h["controls"]))


if __name__=="__main__":
    main()
