"""NR01: compare all answers to the full and duplicated-input prefill endpoints."""
from collections import defaultdict

import numpy as np

from common import parent_file,read_jsonl,save
from fruitqa.design import KEYS,NUMERIC,RECORD,DECISIONS,WORDS,parse
from fruitqa.score import collect,measures,matched
from scorecard import read,parents,table,dump_metrics,metric

METHODS = ("mean","post","repeat","rep.mean","rep.weight","rep.last",
           "full","full.mean","full.weight","full.first","full.last")
PAIRS = (("mean","post"),("post","rep.weight"),("repeat","rep.weight"),
         ("rep.mean","rep.weight"),("rep.last","rep.weight"),("full","full.weight"),
         ("full.mean","full.weight"),("full.first","full.weight"),("full.last","full.weight"),
         ("mean","full.weight"),("post","full.weight"))
HEAVY = {"post","rep.weight","rep.last","full.weight","full.first","full.last"}


def state_info(outputs):
    layout,checks = {},defaultdict(list)
    for i,z in enumerate(outputs):
        assert list(z["answers"])==list(z["details"])==list(METHODS)
        for name,m in z["details"].items():
            n = 196 if name in ("repeat","full") else 49
            assert m["weighted"]==(name in HEAVY)
            assert m["k"]==n and m["layers"]*2==m["buffers"] and m["all_bytes"]==m["storage"]
            assert (n+m["pre"])*m["visual_bytes"]==n*m["storage"]
            assert ("prefix_hash" in m)==(name in ("mean","repeat","full"))
            shape = {t:u for t,u in m.items() if t!="prefix_hash"}
            assert shape==layout.setdefault(name,shape)
        for name,test in z["checks"].items():
            assert name.startswith("parent.") or not i
            assert 0<=test["seq"]<=test["first"]<=test["n"] and np.isfinite(test["max_error"])
            checks[name].append(test)
    report = [dict(arm=k,**q,prefill=(49 if k in ("mean","post") else 196)) for k,q in layout.items()]
    audits = [dict(arm=k,items=len(a),n=sum(q["n"] for q in a),seq=sum(q["seq"] for q in a),
                   first=sum(q["first"] for q in a),max_error=max(q["max_error"] for q in a))
              for k,a in checks.items()]
    return report,audits


def centered(arm,key):
    # Logit differences only, using the candidate set appropriate for the specific question.
    z = np.asarray(arm[key]["scores"])
    assert z.shape==(12,) and np.isfinite(z).all()
    v = z[:10] if key in NUMERIC+RECORD else z[10:]
    return v-v.mean()


def compare(data,source,target):
    rows = []
    for name,keys in (("all",KEYS),("number",NUMERIC),("record",RECORD),("binary",DECISIONS)):
        count = win = changed = earlier = later = equal = mismatch = 0
        gap = []
        vis = []
        for d in data:
            y = d["truth"]
            u,v = [d["raw"][k] for k in (source,target)]
            a,b = [d["answers"][k] for k in (source,target)]
            for key in keys:
                count += 1
                earlier += int(a[key]==y[key])
                later += int(b[key]==y[key])
                changed += int(a[key]!=b[key])
                win += int(b[key]==y[key] and a[key]!=y[key])
                equal += int(u[key]["tokens"]==v[key]["tokens"])
                mismatch += int(u[key]["tokens"][0]!=v[key]["tokens"][0])
                gap.append(np.mean(np.square(centered(u,key)-centered(v,key))))
                vis.append(np.mean(np.square(centered(u,key)-centered(d["raw"]["blind"],key))))
        rows.append(dict(base=source,arm=target,group=name,n=count,source=earlier,hit=later,changed=changed,
                         gain=win,loss=earlier-later+win,seq=equal,first=count-mismatch,rms=np.sqrt(np.mean(gap)),
                         relative=np.sqrt(np.mean(gap)/np.mean(vis))))
    return rows


def main():
    ids = parents()
    h = read(ids[2])
    data,b = collect(ids[0],ids[1])
    assert h["inputs"][0]==ids[1] and h["panel"]==ids[0] and h["model"]==b["model"]
    assert h["tokens"]==b["tokens"] and h["words"]==list(WORDS) and h["keys"]==list(KEYS)
    original = read_jsonl(parent_file(ids[2],"answers.jsonl"))
    info,checks = state_info(original)
    for r,z in zip(data,original,strict=True):
        assert r["ticket"]==z["ticket"]
        for k,answers in z["answers"].items():
            r["raw"][k] = dict(zip(KEYS,answers,strict=True))
            r["answers"][k] = {q:parse(q,t["raw"]) for q,t in r["raw"][k].items()}
    rows,qs,moves = measures(data,METHODS,PAIRS)
    table("counts.csv",rows)
    table("components.csv",qs)
    table("moves.csv",moves)
    table("storage.csv",info)
    table("checks.csv",checks)
    table("drift.csv",[r for k in ("full","repeat") for a in METHODS if a!=k for r in compare(data,k,a)])
    table("matched.csv",matched(data,METHODS,()))
    dump_metrics([metric("cached inventory "+h["model"],"mmad",v["arm"],"answer",v["hit"],
                         "correct","counts.csv") for v in rows if v["group"]=="all"])
    save("summary.json",dict(inputs=ids,model=h["model"],n=len(data),methods=METHODS))


if __name__=="__main__":
    main()
