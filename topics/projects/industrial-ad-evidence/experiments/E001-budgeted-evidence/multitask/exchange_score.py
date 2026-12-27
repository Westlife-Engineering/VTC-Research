"""MF02a. Compare targeted with same-size placebo swaps on paired images and identical questions."""
from collections import Counter
import sys

import numpy as np

from common import expired, parent_file, read_jsonl, save
from multitask.grade import ALL, bootstrap, collect, item
from multitask.panel import panel
from multitask.regions import plan
from multitask.release import BOX, load
from scorecard import dump_metrics, metric, parents, read, table

TASKS = ("ad.bad","class","loc","describe","reason")
SIZES = ("full","mean")
CONDITIONS = ("query","normal","drop.target","drop.control","add.target","add.control")
CHECK = {"full.query":"full","full.normal":"reference","mean.query":"mean"}


def join(inputs):
    base = read(inputs[0])
    data,model = collect(base["inputs"])
    assert len(data)==base["n"]==144 and model==base["model"]
    idx = {r["id"]:(r,d,dict(q)) for r,d,q in data}
    boxes = load("mmad_bbox.json",BOX)
    covered,groups,skips = set(),[],[]
    for rid in inputs[1:]:
        h = read(rid)
        assert h["model"]==model and h["cap"]==8 and h["side"]==392
        assert all(read(s)["panel"]==h["panel"] and read(s)["tokens"]==h["tokens"] for s in base["inputs"])
        jobs = [r for r in panel(h["panel"],h["part"],h["src"]) if r["status"]=="abnormal"]
        ans = read_jsonl(parent_file(rid,"exchange.jsonl"))
        assert len(ans)==len(jobs)==h["n"]+h["skipped"] and h["calls"]==12*h["n"]
        assert h["q"]==sum(len(a.get("questions",[])) for a in ans)
        for job,a in zip(jobs,ans,strict=True):
            r,d,ref = idx[a["id"]]
            assert job==r and r["id"] not in covered and set(ref)==set(TASKS)
            covered.add(a["id"])
            assert a["image"]==r["sha256"] and a["normal"]==r["reference_sha256"]
            region = plan(boxes[r["id"]])
            assert region==a["region"]
            if not region["eligible"]:
                skips.append(r["source"])
                assert "arms" not in a
                continue
            assert d["template"]==a["template"] and d["questions"]==a["questions"]
            assert set(a["arms"])=={k+"."+s for k in SIZES for s in CONDITIONS}
            for k,b in CHECK.items():
                assert a["arms"][k]==d["arms"][b],(rid,k,a["id"])
            observations = {t:{} for t in ref}
            for name,u in a["arms"].items():
                size,arm = name.split(".",1)
                assert u["selected"]==d["arms"][size]["selected"]
                for q,t,v in zip(r["questions"],ref,u["answers"],strict=True):
                    observations[t][size,arm] = item(q,v,h["tokens"])
            groups.append((r,region,observations))
    assert len(covered)==len(groups)+len(skips)
    return groups,model,skips


def endpoints(a):
    def z(t,key):
        return a[t][key]
    y,base = "query","normal"
    out = dict(hit=z(y,"hit"),normal=z(base,"hit"),margin=z(y,"margin")-z(base,"margin"),
               drop=z("drop.target","hit"),control=z("drop.control","hit"),
               add=z("add.target","hit"),addcontrol=z("add.control","hit"))
    for name,original,mult in (("drop",y,-1),("add",base,1)):
        u,v = name+".target",name+".control"
        for target,s in ((u,""),(v,"c")):
            tag = name+s
            out[tag+"_change"] = int(z(target,"resp")!=z(original,"resp"))
            out[tag+"_gain"] = int(z(target,"hit") and not z(original,"hit"))
            out[tag+"_loss"] = int(z(original,"hit") and not z(target,"hit"))
            out[tag+"_diff"] = mult*(z(target,"margin")-z(original,"margin"))
            out[tag+"_abs"] = abs(out[tag+"_diff"])
        out[name+"_hit"] = mult*(z(u,"hit")-z(v,"hit"))
        out[name+"_effect"] = mult*(z(u,"margin")-z(v,"margin"))
        out[name+"_excess"] = out[name+"_abs"]-out[name+"c_abs"]
    for key in ("hit","effect","excess"):
        out["avg_"+key] = (out["drop_"+key]+out["add_"+key])/2
    return out


def pool(items,boot):
    row = dict(n=len(items))
    means = {"margin","drop_diff","dropc_diff","add_diff","addc_diff","drop_abs","dropc_abs","add_abs","addc_abs"}
    intervals = {"drop_effect","add_effect","avg_effect","avg_hit","avg_excess","drop_hit","add_hit","margin"}
    for key in items[0]:
        x = np.array([v[key] for v in items])
        if key.endswith(("_effect","_excess")) or key in means:
            row[key] = x.mean()
            y = x[boot].mean(1)
        else:
            row[key] = x.sum()
            y = x[boot].sum(1)
        if key in intervals:
            row[key+"_lo"],row[key+"_hi"] = np.percentile(y,[2.5,97.5])
    return row


def main():
    inputs = parents()[:int(sys.argv[1])]
    groups,model,skips = join(inputs)
    out,summary,metrics = [],[],[]
    for name in ("all","contained","partial","matched"):
        expired()
        g = [(r,u,x) for r,u,x in groups if name=="all" or (name=="contained" and u["fraction"]==1)
             or (name=="partial" and u["fraction"]<1) or (name=="matched" and u["radial"]==0)]
        if not g:
            continue
        boot = bootstrap([r["source"] for r,u,x in g])
        stats = dict(model=model,group=name,n=len(g),sources=len({r["source"] for r,u,x in g}),
                     pure_mirror=sum(u["mirror"]==0 for r,u,x in g))
        for col in ("occupied","area","fraction","radial","mirror"):
            z = np.array([u[col] for r,u,x in g])
            stats.update({col:z.mean(),col+"_med":np.median(z),col+"_min":z.min(),col+"_max":z.max()})
        summary.append(stats)
        for task in TASKS:
            values = {}
            for size in SIZES:
                values[size] = [endpoints({k:obs[task][size,k] for k in CONDITIONS}) for r,u,obs in g]
            values["mean-full"] = [{k:m[k]-f[k] for k in m} for f,m in zip(values["full"],values["mean"],strict=True)]
            for size,items in values.items():
                row = dict(model=model,group=name,task=task,size=size,**pool(items,boot))
                out.append(row)
                if name=="all":
                    metrics.append(metric("mmad.swaps."+task,"mmad",model+"."+size,"avg_effect",
                                          row["avg_effect"],"logit","effects.csv"))
    table("effects.csv",out)
    table("geometry.csv",summary)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=inputs,model=model,total=len(groups)+len(skips),n=len(groups),
                             excluded=dict(Counter(skips)),bootstrap=4096,seed=2481,exact_control_checks=len(groups)*3,
                             question_count=sum(len(r["questions"]) for r,u,a in groups)))


if __name__=="__main__":
    main()
