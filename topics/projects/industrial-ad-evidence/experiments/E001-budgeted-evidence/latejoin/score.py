"""PS01. Do not equate the number of visible image keys with time saved."""
from collections import defaultdict

import numpy as np
from common import parent_file,read_jsonl,save,sha
from crossdensity.compare import measure
from identical.freeze import restore
from latejoin.core import WINDOWS,indices
from scorecard import parents,read,table


def pair(d,row,tokens,keys=WINDOWS):
    assert row["uid"]==d["uid"] and d["digests"]==[u["image"] for u in row["cases"]]
    old,new = row["cases"]
    assert old["arms"]["none"]==new["arms"]["none"]
    assert all(tuple(z["arms"])==keys for z in row["cases"])
    gold = np.array([[tokens["ABCD".index(a)] for a in v["targets"]] for v in d["views"]]).T
    assert gold.shape==(2,2) and (gold[:,0]==gold[::-1,1]).all()
    per = {}
    for a in keys:
        answers = [u["arms"][a] for u in row["cases"]]
        z = measure(d["views"],answers,tokens)
        p = np.array([v["top"] for v in answers])
        ok = p==gold
        g = np.array([z["first_order"],z["swap_order"]])
        assert int(ok.sum())==z["hits"]
        if a=="full":
            ref,choice,truth = g,p,ok
        assert a!="none" or np.all(g==0)
        diff = g-ref
        per[a] = dict(g=g,same=int((p==choice).sum()),hits=z["hits"],four=z["four"],
                    d=z["sepboth"],strong=int(g.min()>.0625),abs_d=z["abs_d"],valid=z["valid"],
                    mae=np.abs(diff).mean(),gain=int((ok&~truth).sum()),loss=int((truth&~ok).sum()),
                    d_gain=int(g.min()>0>=ref.min()),d_loss=int(g.min()<=0<ref.min()),
                    same_image=int((p[0]==p[1]).sum()),mass=z["mass"])
    return per


def rows(model,group,data,keys=WINDOWS):
    r = np.array([d["full"]["g"] for d in data]).ravel()
    for a in keys:
        z = np.array([d[a]["g"] for d in data]).ravel()
        result = dict(model=model,group=group,arm=a,pairs=len(data),answers=4*len(data))
        for k in data[0][a]:
            if k=="g":
                continue
            f = np.mean if k in ("mae","abs_d","mass") else np.sum
            result[k] = f([d[a][k] for d in data])
        if r@r:
            result["projection"] = z@r/(r@r)
        yield result


def compare(model,data):
    for a,b in (("Fq","early"),("Fq","spread"),("Fq","mean"),("F4","Fq"),("F1","F4"),
                ("F16","M16"),("Mq","mean"),("F1","M1"),("Fh","full")):
        for k in ("hits","same","d","mae","four"):
            unit = 4 if k in ("hits","same") else 1
            delta = np.array([x[a][k]-x[b][k] for x in data])/unit
            lo,hi = np.quantile(delta[np.random.default_rng(2712).integers(len(data),size=(4096,len(data)))].mean(1),[.025,.975])
            yield dict(model=model,left=a,right=b,quantity=k,pairs=len(data),delta=delta.mean(),
                greater=int((delta>0).sum()),lower=int((delta<0).sum()),lo=lo,hi=hi)


def cost(model,items,depth):
    # Two orders per image. One text template per order, reused on both images.
    n = np.array([v["n"] for v in items])
    pre, = {v["pre"] for v in items}
    w, = {v["w"] for v in items}
    for a in WINDOWS:
        k = 0 if a=="none" else w//4 if a=="mean" or a[0]=="M" else w
        u = np.asarray([len(indices(t,a)) for t in n])
        active = n if a in ("early","spread") else u
        yield dict(model=model,arm=a,prefix=pre,depth=depth,visual=k,questions=4*len(n),suffix_min=n.min(),
           suffix_max=n.max(),suffix=4*n.sum(),visible_min=u.min(),visible_max=u.max(),
           visible=4*u.sum(),actual_tail=4*active.sum(),blind_needed=2*(n-active).sum(),
           allowed=4*k*u.sum(),relative=k*u.sum()/(w*n.sum()),
           template_bytes=2*(n-active).sum()*depth*(4 if model=="7B" else 32)*128*2*2)


def main():
    frozen,qa,la = parents()[:3]
    data = restore(frozen,"pilot")
    quality,costs,comparison,audit,switch = [],[],[],[],[]
    ref = {}
    for model,origin in (("7B",qa),("LLaVA7",la)):
        h = read(origin)
        assert h["model"]==model and h["inputs"][0]==frozen and h["part"]=="pilot"
        p = parent_file(origin,"join.jsonl")
        assert sha(p.read_bytes())==h["digest"]
        items = read_jsonl(p)
        assert len(items)==len(data)==24 and tuple(h["arms"])==WINDOWS
        groups,checks = defaultdict(list),defaultdict(list)
        for i,((d,rs),item) in enumerate(zip(data,items,strict=True)):
            per = pair(d,item,h["tokens"])
            for g in ("all",d["task"],"abnormal" if d["task"] not in ("analysis","object") else "normal"):
                groups[g].append(per)
            for r in item["cases"]:
                for k,v in r["checks"].items():
                    checks[k].append(v)
        assert len(groups["abnormal"])==16 and len(groups["normal"])==8
        for g,parts in groups.items():
            quality.extend(rows(model,g,parts))
        costs.extend(cost(model,items,h["depth"]))
        comparison.extend(compare(model,groups["all"]))
        for key,values in checks.items():
            assert len(values)==(2 if key.startswith("mask.") else 48)
            audit.append(dict(model=model,control=key,n=2*len(values),
                same=sum(x["same"] for x in values),peak=max(x["max_error"] for x in values)))
        ref[model] = groups["all"]
    for a in WINDOWS:
        left,right = (np.asarray([g[a]["d"] for g in ref[t]],bool) for t in ("7B","LLaVA7"))
        switch.append(dict(arm=a,n=len(left),both=(left&right).sum(),q_only=(left&~right).sum(),
                    l_only=(~left&right).sum(),neither=(~left&~right).sum()))
    for name,items in (("quality",quality),("cost",costs),("changes",comparison),("audit",audit),("overlap",switch)):
        table(name+".csv",items)
    save("summary.json",dict(inputs=parents(),n=len(data),arms=WINDOWS))


if __name__=="__main__":
    main()
