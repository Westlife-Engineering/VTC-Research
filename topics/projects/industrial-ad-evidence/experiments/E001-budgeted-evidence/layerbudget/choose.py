"""PC05. Can a model-level cache interval be chosen from unlabeled pilot responses?

Post-hoc. The measurements used to motivate this question have already been seen.
The decision functions never read the true labels; grouping into opposing-image
pairs and the development panels themselves did use the existing annotations.
"""
from collections import Counter,defaultdict
import numpy as np
from common import parent_file,read_jsonl,save
from crossdensity.compare import measure
from identical.freeze import restore
from scorecard import parents,read,table

MODELS = ("3B","7B","LLaVA7")
WINDOWS = {"front":(0,1),"center":(1,2),"back":(2,3)}
COSTS = ("point","pair","common")
FIXED = ("full","none","mean","edges","front","center","back","drop3")


def block(r,key):
    raw = np.asarray([c["arms"][key]["scores"] for c in r["cases"]],dtype=float)[...,:4]
    assert raw.shape==(2,2,4) and np.isfinite(raw).all()
    return raw-raw.mean(-1,keepdims=True)


def trace(r):
    # Inputs are only candidate logits, no targets, accuracy or option choice order.
    delta = np.stack([block(r,"drop"+str(i))-block(r,"full") for i in range(4)])
    answer = dict(point=np.abs(delta).mean((1,2,3)),
                  pair=np.abs((delta[:,0]-delta[:,1])/2).mean((1,2)),
                  common=np.abs((delta[:,0]+delta[:,1])/2).mean((1,2)))
    return answer


def choose(x):
    assert x.shape==(4,) and np.all(x>=0)
    return max(WINDOWS,key=lambda k:sum(x[i] for i in WINDOWS[k]))


def rules(pilot,model):
    log = []
    selected = {}
    tasks = sorted({x["task"] for x in pilot})
    for task in ("all",*tasks):
        items = [u for u in pilot if task in ("all",u["task"])]
        assert len(items)==(24 if task=="all" else 4)
        for cost in COSTS:
            arr = np.stack([x["trace"][cost] for x in items])
            drop = arr.mean(0)
            out = choose(drop)
            selected[task,cost] = out
            choices = [choose(np.delete(arr,j,0).mean(0)) for j in range(len(items))]
            log.append(dict(model=model,task=task,cost=cost,n=len(items),select=out,
                **{"loss"+str(i):a for i,a in enumerate(drop)},
                matches=sum(v==out for v in choices),**{k:choices.count(k) for k in WINDOWS}))
    return selected,log


def match(key,raw,items,seen):
    h = read(key)
    m = h["model"]
    assert m in MODELS and h["inputs"][0]==raw
    records = read_jsonl(parent_file(key,"depth.jsonl"))
    assert len(records)==h["n"]
    for r in records:
        uid = r["uid"]
        assert uid not in seen[m]
        d,rs = items[uid]
        assert d["pilot"]==(h["part"]=="pilot")
        assert [x["image"] for x in r["cases"]]==d["digests"]==[a["sha256"] for a in rs]
        assert r["cases"][0]["arms"]["none"]==r["cases"][1]["arms"]["none"]
        status, = {a["status"] for a in rs}
        item = dict(uid=uid,task=d["task"],status=status,pilot=d["pilot"])
        if item["pilot"]:
            item["trace"] = trace(r)
        else:
            def readout(name):
                replies = [c["arms"][name] for c in r["cases"]]
                pred = np.asarray([b["top"] for b in replies])
                z = measure(d["views"],replies,h["tokens"])
                return dict(words=pred,hit=z["hits"],four=z["four"],direction=z["sepboth"],
                            delta=np.asarray([z["first_order"],z["swap_order"]]))
            item["result"] = {a:readout(a) for a in FIXED}
        seen[m][uid] = item


def report(choice,rows):
    side = Counter()
    v = []
    for row in rows:
        key = choice(row)
        side[key] += 1
        z = row["result"]
        full,none,y = (z[k] for k in ("full","none",key))
        agree = full["words"]==y["words"]
        diff = full["words"]!=none["words"]
        v.append(dict(hits=y["hit"],four=y["four"],direction=y["direction"],
                      same=agree.sum(),endpoints=diff.sum(),follow=(agree&diff).sum(),
                      same_all=int(agree.all()),abs_d=np.abs(y["delta"]).mean(),
                      mae=np.abs(y["delta"]-full["delta"]).mean()))
    stats = {k:(np.mean if k in ("abs_d","mae") else np.sum)([s[k] for s in v]) for k in v[0]}
    return dict(n=len(rows),answers=len(rows)*4,**{k:side[k] for k in WINDOWS},**stats)


def main():
    ids = parents()
    frozen = ids[0]
    jobs = {d["uid"]:(d,rs) for d,rs in restore(frozen)}
    assert len(jobs)==129
    seen = defaultdict(dict)
    for rid in ids[1:8]:
        match(rid,frozen,jobs,seen)
    logs,tables,pairing = [],[],[]
    for model in MODELS:
        u = seen[model]
        assert set(u)==set(jobs)
        pilot,rest = [[u[k] for k in jobs if u[k]["pilot"]==part] for part in (True,False)]
        assert len(pilot)==24 and len(rest)==105
        ruleset,meta = rules(pilot,model)
        logs.extend(meta)
        for group in ("all","abnormal","normal",*sorted({r["task"] for r in rest})):
            subset = [r for r in rest if group in ("all",r["status"],r["task"])]
            if not subset:
                continue
            frame = dict(model=model,group=group)
            for fixed in FIXED:
                tables.append(dict(**frame,policy=fixed,**report(lambda r:fixed,subset)))
            for k in COSTS:
                for scope in ("all","task"):
                    def choice(row):
                        return ruleset["all" if scope=="all" else row["task"],k]
                    tables.append(dict(**frame,policy=scope+"."+k,**report(choice,subset)))
    for key in ("front","center","back","drop3","mean"):
        for first,second in (("3B","7B"),("3B","LLaVA7"),("7B","LLaVA7")):
            def flip(model):
                def a(u):
                    w = u["result"]
                    return w[key]["words"]!=w["full"]["words"]
                return np.stack([a(seen[model][k]) for k in jobs if not jobs[k][0]["pilot"]])
            x,y = flip(first),flip(second)
            assert x.shape==y.shape==(105,2,2)
            pairing.append(dict(first=first,second=second,arm=key,n=x.size,
                  changed1=x.sum(),changed2=y.sum(),both=(x&y).sum(),neither=(~x&~y).sum()))
    table("selection.csv",logs)
    table("readout.csv",tables)
    table("overlap.csv",pairing)
    save("summary.json",dict(inputs=ids,pilot=24,rest=105,models=MODELS,intervals=WINDOWS))


if __name__=="__main__":
    main()
