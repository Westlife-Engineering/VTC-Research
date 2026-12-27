"""PC04. Matched images, task options, option order, and first-vocabulary-token scoring with PH."""
from collections import defaultdict
import sys

import numpy as np

from common import parent_file,read_jsonl,save
from crossdensity.compare import measure
from identical.freeze import restore
from layerbudget.columns import schedule
from layerbudget.pairs import methods
from scorecard import parents,read,table


def detail(d,rows,tokens,arms):
    assert d["views"][0]["targets"]==d["views"][1]["targets"][::-1]
    gold = np.asarray([[tokens["ABCD".index(v)] for v in q["targets"]] for q in d["views"]]).T
    pred = {a:np.array([u["arms"][a]["top"] for u in rows]) for a in ("native",*arms)}
    assert rows[0]["arms"]["none"]==rows[1]["arms"]["none"]
    ref = pred["full"]
    diff = ref!=pred["none"]
    out = {}
    for a in arms:
        p = pred[a]
        z = measure(d["views"],[u["arms"][a] for u in rows],tokens)
        assert z["hits"]==(p==gold).sum()
        out[a] = dict(**z,same=(p==ref).sum(),same_native=(p==pred["native"]).sum(),
            saved=((p==gold)&(ref!=gold)).sum(),lost=((p!=gold)&(ref==gold)).sum(),
            different=diff.sum(),follow=(diff&(p==ref)).sum(),induced=(~diff&(p!=ref)).sum(),
            opposite=(p[0]!=p[1]).sum())
    return out


def variation(group,a):
    return np.asarray([[x[a]["first_order"],x[a]["swap_order"]] for x in group])


def aggregate(group,arms,depth):
    result = []
    r = variation(group,"full")
    for arm in arms:
        z = variation(group,arm)
        assert arm!="none" or np.all(z==0)
        row = dict(arm=arm,n=4*len(group),pairs=len(group),row_layers=sum(schedule(depth,arm)),
                projection=(z*r).sum()/(r*r).sum() if r.any() else "",
                mae=np.abs(z-r).mean(),strong_both=(z.min(1)>.0625).sum(),
                retains_both=((z.min(1)>0)&(r.min(1)>0)).sum(),
                same_sign_both=(np.sign(z)==np.sign(r)).all(1).sum())
        for k in group[0][arm]:
            f = np.mean if k in ("evidence","abs_d","first_order","swap_order","bias","mass") else np.sum
            row[k] = f([u[arm][k] for u in group])
        result.append(row)
    return result


def changes(rows,arms):
    rng = np.random.default_rng(47031)
    take = rng.integers(len(rows),size=(4096,len(rows)))
    ref = variation(rows,"full")
    for a,b in (("center","edges"),("band2","band1"),("drop2","drop1"),("drop3","full"),("front","back")):
        if a not in arms:
            continue
        for key in ("same","hits","abs_d","sepboth","mae"):
            def v(c):
                if key=="mae":
                    return np.abs(variation(rows,c)-ref).mean(1)
                return np.array([t[c][key] for t in rows])/(4 if key in ("same","hits") else 1)
            delta = v(a)-v(b)
            lo,hi = np.quantile(delta[take].mean(1),[.025,.975])
            yield dict(pairs=len(rows),left=a,right=b,quantity=key,delta=delta.mean(),lo=lo,hi=hi,
                       win=(delta>0).sum(),loss=(delta<0).sum())


def main():
    n = int(sys.argv[1])
    ids = parents()
    data = defaultdict(list)
    cases = defaultdict(list)
    got = set()
    ref = read(ids[1])
    model,part = ref["model"],ref["part"]
    depth = ref["depth"]
    assert depth=={"3B":36,"7B":28}[model]
    menu = methods(part)
    jobs = restore(ids[0],part)
    for key in ids[1:n+1]:
        h = read(key)
        i,m = map(int,h["fragment"].split("/"))
        assert m==n and h["model"]==model and h["part"]==part and h["panel"]==ids[0]
        assert h["details"]==ref["details"] and tuple(h["arms"])==menu and h["tokens"]==ref["tokens"]
        for a,y in h["details"].items():
            assert y["widths"]==list(schedule(depth,a)) and y["storage"]==y["bytes_total"]
        raw = read_jsonl(parent_file(key,"depth.jsonl"))
        assert len(raw)==h["n"]
        for (d,rs),r in zip(jobs[i::m],raw,strict=True):
            assert d["uid"]==r["uid"] and r["uid"] not in got
            got.add(r["uid"])
            imgs = r["cases"]
            assert [c["image"] for c in imgs]==d["digests"]==[u["sha256"] for u in rs]
            assert imgs[0]["template"]==imgs[1]["template"] and imgs[0]["origin"]!=imgs[1]["origin"]
            for x in imgs:
                for tag,q in x["checks"].items():
                    cases[tag].append(q)
            obs = detail(d,imgs,h["tokens"],menu)
            for level in ("all",d["task"]):
                data[level].append(obs)
    assert len(got)==len(jobs)==(24 if part=="pilot" else 105)
    audit = [dict(source=tag,n=sum(q["n"] for q in rows),same=sum(q["first"] for q in rows),
               max_error=max(q["max_error"] for q in rows)) for tag,rows in cases.items()]
    table("audit.csv",audit)
    table("scores.csv",[dict(model=model,part=part,task=t,**r) for t,group in data.items()
                  for r in aggregate(group,menu,depth)])
    table("changes.csv",list(changes(data["all"],menu)))
    save("summary.json",dict(inputs=ids,part=part,model=model,n=len(got),arms=menu))


if __name__=="__main__":
    main()
