"""MQ01. Image intervention sensitivity relative to matched full and mean controls."""
import sys

import numpy as np

from common import expired,parent_file,read_jsonl,save
from attentionqa.mass import ARMS
from multitask.exchange_score import TASKS, join
from multitask.grade import bootstrap
from multitask.panel import panel
from multitask.vqa import ABC
from scorecard import dump_metrics,metric,parents,read,table


def onearm(ex,arm,i,q):
    correct = ABC.index(q["answer"])
    options = len(q["options"])
    x = np.asarray([ex[key][arm]["pair"][i][:options] for key in ("query","reference")])
    assert x.shape==(2,options) and np.isfinite(x).all()
    # correct relative to each alternative, separately for query and normal input
    d = x[:,[correct]]-np.delete(x,correct,axis=1)
    y = d[0]-d[1]
    return dict(point=d[0].min(),normal_point=d[1].min(),response=y.mean(),
                nearest=d[0].min()-d[1].min(),size=np.sqrt(np.mean(y*y)),
                yes=int(d[0].min()>0),tie=int(d[0].min()==0),normal_yes=int(d[1].min()>0),
                relative=int(y.mean()>0),rank=np.mean(d[0]>0)-np.mean(d[1]>0),
                mass=float(ex["query"][arm]["mass"][i]))


def load(inputs):
    raw = read(inputs[0])["inputs"]
    groups,model,skips = join(raw)
    assert len(groups)==96 and not skips
    ref = {r["id"]:(r,o) for r,g,o in groups}
    original = {a["id"]:a for rid in raw[1:] for a in read_jsonl(parent_file(rid,"exchange.jsonl"))}
    seen = set()
    data = []
    checks = []
    for rid in inputs[1:]:
        h = read(rid)
        assert h["model"]==model and h["arms"]==list(ARMS)
        jobs = [r for r in panel(h["panel"],h["part"],h["src"]) if r["status"]=="abnormal"]
        obs = read_jsonl(parent_file(rid,"mass.jsonl"))
        assert len(jobs)==len(obs)==h["n"]
        for row,ex in zip(jobs,obs,strict=True):
            r,o = ref[ex["id"]]
            assert row==r and r["id"] not in seen
            seen.add(r["id"])
            g = original[r["id"]]
            assert all(ex[k]==g[k] for k in ("template","questions","image","normal"))
            for source,role in (("query","query"),("reference","normal")):
                for a in ("full","mean"):
                    b = ex[source][a]
                    prev = g["arms"][a+"."+role]
                    assert b["content"]==prev["content"] and b["selected"]==prev["selected"]
                    z = np.array([t["scores"] for t in prev["answers"]])
                    top = np.array([t["tokens"][0] for t in prev["answers"]])
                    diff = np.abs(z-np.array(b["pair"]))
                    checks.append((source,a,diff,(np.array(b["top"])==top)))
                b,c = [ex[source][a] for a in ("mean","discount")]
                checks.append((source,"discount",np.abs(np.array(b["pair"])-np.array(c["pair"])),
                               np.array(b["top"])==c["top"]))
            out = {}
            for i,(q,task) in enumerate(zip(r["questions"],o,strict=True)):
                values = {a:onearm(ex,a,i,q) for a in ARMS}
                for v in values.values():
                    v["full_error"] = abs(v["response"]-values["full"]["response"])
                    v["mean_error"] = abs(v["response"]-values["mean"]["response"])
                out[task] = values
            data.append((r,out))
    return data,checks,model


def main():
    inputs = parents()[:int(sys.argv[1])]
    data,checks,model = load(inputs)
    audit,answers,moves,metrics = [],[],[],[]
    for source in ("query","reference"):
        for arm in ("full","mean","discount"):
            diff = np.concatenate([d for s,a,d,m in checks if s==source and a==arm])
            same = np.concatenate([m for s,a,d,m in checks if s==source and a==arm])
            audit.append(dict(model=model,source=source,arm=arm,items=len(same),top=same.sum(),
                              maxpair=diff.max(),avgpair=diff.mean(),exact=(diff==0).all(1).sum()))
    for task in (*TASKS,"all"):
        expired()
        group = [r["source"] for r,v in data]
        boot = bootstrap(group)
        for arm in ARMS:
            rows = [[z[arm] for t,z in v.items() if t==task or task=="all"] for r,v in data]
            base = [[z["mean"] for t,z in v.items() if t==task or task=="all"] for r,v in data]
            n = sum(len(x) for x in rows)
            fields = {}
            for k in rows[0][0]:
                x = np.array([[z[k] for z in a] for a in rows])
                fields[k] = x.sum() if k in ("yes","tie","normal_yes","relative") else x.mean()
                if k in ("response","size","nearest","yes","full_error","normal_yes"):
                    y = np.array([[z[k] for z in a] for a in base])
                    d = (x-y).mean(1)
                    lo,hi = np.percentile(d[boot].mean(1),[2.5,97.5])
                    moves.append(dict(model=model,task=task,arm=arm,measure=k,n=n,
                                      delta=d.mean(),lo=lo,hi=hi,up=(x>y).sum(),down=(x<y).sum()))
            answers.append(dict(model=model,task=task,arm=arm,n=n,images=len(rows),**fields))
            metrics.append(metric("mmad.multiplicity."+task,"mmad",model+"."+arm,"response",
                                  fields["response"],"logit","answers.csv"))
    table("answers.csv",answers)
    table("moves.csv",moves)
    table("checks.csv",audit)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=inputs,n=len(data),model=model,seed=2481,bootstrap=4096))


if __name__=="__main__":
    main()
