"""PC. Count real prefix storage, and audit conditional answer use relative to no visual memory."""
from collections import defaultdict
import sys

import numpy as np

from common import expired,save,parent_file,read_jsonl
from kvreduce.multi_score import score
from layerbudget.columns import RECIPES,schedule
from multitask.grade import TASK,ALL,item
from multitask.panel import panel
from scorecard import dump_metrics,metric,parents,read,table


def collect(panel_id,runs):
    data,seen = [],set()
    audit,storage = defaultdict(list),{}
    meta = set()
    for rid in runs:
        h = read(rid)
        methods = RECIPES[h["recipe"]]
        assert h["panel"]==panel_id and h["methods"]==list(methods) and h["cap"]==8
        meta.add((h["part"],h["model"],h["depth"],tuple(h["tokens"]),methods))
        u = read_jsonl(parent_file(rid,"answers.jsonl"))
        assert len(u)==h["n"]
        for i,(x,z) in enumerate(zip(panel(panel_id,h["part"],h["sources"]),u,strict=True)):
            expired()
            assert x["id"]==z["id"] and x["id"] not in seen
            seen.add(x["id"])
            assert z["questions"]==[q["id"] for q in x["questions"]]
            assert list(z["answers"])==list(z["details"])==list(methods)
            for name,d in z["details"].items():
                assert len(z["answers"][name])==len(x["questions"])
                assert list(schedule(h["depth"],name))==d["widths"]
                assert d["storage"]==d["bytes_total"] and sum(d["widths"])==d["row_layers"]
                assert (h["depth"]*d["pre"]+d["row_layers"])*d["bytes_visual"]==d["row_layers"]*d["storage"]
                assert d==storage.setdefault(name,d)
            for k,d in z["checks"].items():
                assert (i<2 or not k.startswith("padded.")) and 0<=d["seq"]<=d["first"]<=d["n"]
                audit[k].append(d)
            group = []
            for j,q in enumerate(x["questions"]):
                name = TASK[q["task"]]
                if name=="ad":
                    name += ".bad" if x["status"]=="abnormal" else ".good"
                answers = {}
                for arm in methods:
                    a = z["answers"][arm][j]
                    seq = a["tokens"]
                    assert 0<len(seq)<=h["cap"] and a["stop"] in ("cap","eos")
                    v = item(q,a,h["tokens"])
                    opts = np.array(a["scores"][:len(q["options"])])
                    answers[arm] = dict(**v,seq=seq,logits=opts-opts.mean())
                group.append((name,answers))
            data.append((x["source"],x["status"],group))
    (part,model,depth,tokens,methods), = meta
    assert (len(data),sum(len(g) for s,t,g in data))==((24,119) if part=="pilot" else (120,593))
    report = [dict(arm=k,depth=depth,pre=d["pre"],layers_with_image=sum(w>0 for w in d["widths"]),
           prefill=49 if k=="mean" else 196,visual=d["bytes_visual"],storage=d["storage"],
           row_layers=d["row_layers"],widths=" ".join(map(str,d["widths"]))) for k,d in storage.items()]
    assert len({z["visual"] for z in report if z["row_layers"]==49*depth})==1
    checks = [dict(source=k,photos=len(z),**{f:sum(v[f] for v in z) for f in ("n","seq","first")},
                   max_error=max(v["max_error"] for v in z)) for k,z in audit.items()]
    return data,report,checks,part,model,methods


def detail(data,methods):
    rows = []
    for t in ("all","abnormal","normal",*ALL):
        qs = [q for s,u,g in data for name,q in g if t in ("all",name,u)]
        base = [q for q in qs if q["full"]["resp"]!=q["none"]["resp"]]
        for a in methods:
            # Conditional readouts only. The text-only and full endpoints may both be wrong.
            movement = np.array([q["full"]["margin"]-q["none"]["margin"] for q in qs])
            trial = np.array([q[a]["margin"]-q["none"]["margin"] for q in qs])
            rows.append(dict(task=t,arm=a,n=len(qs),different=len(base),
                       follows_full=sum(q[a]["resp"]==q["full"]["resp"] for q in base),
                       follows_none=sum(q[a]["resp"]==q["none"]["resp"] for q in base),
                       recoverable=sum(q["full"]["hit"] for q in base),
                       recovered=sum(q["full"]["hit"]*q[a]["hit"] for q in base),
                       hurts=sum(q["none"]["hit"] for q in base),
                       avoided=sum(q["none"]["hit"]*q[a]["hit"] for q in base),
                       induced=sum(q[a]["resp"]!=q["full"]["resp"] and q["full"]["resp"]==q["none"]["resp"] for q in qs),
                       projection=float(movement@trial/(movement@movement)) if movement@movement else "",
                       mae=np.abs(movement-trial).mean()))
    return rows


def main():
    ids = parents()
    n = int(sys.argv[1])
    data,store,audit,part,model,methods = collect(ids[0],ids[1:n+1])
    pairs = [(b,a) for b in ("full","mean") for a in methods if b!=a]
    y,m,dist = score(data,methods,pairs,origins=("full","none"))
    for key,vals in (("scores",y),("moves",m),("distance",dist),("influence",detail(data,methods)),("storage",store),("audit",audit)):
        table(key+".csv",vals)
    dump_metrics([metric("layer visual budget "+part+" "+model,"mmad",r["arm"],"hit",r["hit"],
                    "answers","scores.csv") for r in y if r["task"]=="all"])
    save("summary.json",dict(inputs=ids,part=part,model=model,images=len(data),methods=methods))


if __name__=="__main__":
    main()
