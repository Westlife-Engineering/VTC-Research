"""PO01. Average metrics over starting corners within each MU pair."""
from collections import defaultdict

import numpy as np

from common import parent_file,read_jsonl,save
from crossdensity.compare import measure
from headphase.core import ARMS
from identical.freeze import restore
from scorecard import parents,read,table


def pair(d,cases,tokens):
    assert d["views"][0]["targets"]==d["views"][1]["targets"][::-1]
    gold = np.array([[tokens["ABCD".index(a)] for a in v["targets"]] for v in d["views"]]).T
    assert all(tuple(c["arms"])==ARMS for c in cases)
    record = {}
    for arm in ARMS:
        obs = [c["arms"][arm] for c in cases]
        z = measure(d["views"],obs,tokens)
        top = np.array([o["top"] for o in obs])
        correct = top==gold
        assert z["hits"]==correct.sum()
        m = np.array([z["first_order"],z["swap_order"]])
        if arm=="full":
            ref,pred,hit = m,top,correct
        record[arm] = dict(d_both=z["sepboth"],strong=int(min(m)>.0625),
            d_saved=int(min(m)>0 and min(ref)<=0),d_lost=int(min(m)<=0 and min(ref)>0),
            d_mae=np.abs(m-ref).mean(),d_abs=z["abs_d"],d_signed=z["evidence"],same=(top==pred).sum(),
            valid=z["valid"],hits=z["hits"],saved=(correct&~hit).sum(),lost=(~correct&hit).sum(),
            four=z["four"],four_saved=int(correct.all() and not hit.all()),
            four_lost=int(hit.all() and not correct.all()))
    for a in "ABC":
        record[a] = {k:np.mean([record[a+str(s)][k] for s in range(4)]) for k in record["full"]}
    for r in record.values():
        for k,gain,loss in (("d_both","d_saved","d_lost"),("hits","saved","lost"),("four","four_saved","four_lost")):
            assert r[k]==record["full"][k]+r[gain]-r[loss]
    return record


def aggregate(model,group,data,h):
    for a in data[0]:
        if group!="all" and a not in ("full","mean","A","B","C"):
            continue
        stats = h["accounts"][a+"0" if a in "ABC" else a]
        row = dict(model=model,group=group,pairs=len(data),answers=len(data)*4,arm=a,**stats)
        for k in data[0][a]:
            op = np.mean if k in ("d_mae","d_abs","d_signed") else np.sum
            row[k] = round(float(op([r[a][k] for r in data])),6)
        yield row


def paired(model,data):
    rng = np.random.default_rng(20261227)
    ix = rng.integers(len(data),size=(4096,len(data)))
    for b in ("A","C","mean"):
        for k in ("d_both","d_lost","strong","d_mae","same","hits","lost","four"):
            x = np.array([r["B"][k]-r[b][k] for r in data],float)
            op = np.mean if k=="d_mae" else np.sum
            lo,hi = np.quantile(op(x[ix],axis=1),[.025,.975])
            yield dict(model=model,pairs=len(data),contrast="B-"+b,metric=k,delta=round(op(x),6),
                       lo=round(lo,6),hi=round(hi,6),positive=(x>0).sum(),negative=(x<0).sum())


def main():
    frozen,qwen,llava = parents()
    jobs = restore(frozen,"pilot")
    assert len(jobs)==len({d["uid"] for d,_ in jobs})==24
    assert len({v for d,_ in jobs for v in d["digests"]})==48
    metrics,comparisons,checks,records = [],[],[],[]
    for model,run in (("7B",qwen),("LLaVA7",llava)):
        h = read(run)
        assert h["inputs"][0]==frozen and h["model"]==model and h["n"]==24 and h["part"]=="pilot"
        assert h["tokens"]==read(h["inputs"][1])["tokens"]
        for a in ARMS[1:]:
            assert h["accounts"][a]["bytes_visual"]*4==h["accounts"]["full"]["bytes_visual"]
        groups = defaultdict(list)
        rows = read_jsonl(parent_file(run,"phase.jsonl"))
        old = read_jsonl(parent_file(h["inputs"][1],"depth.jsonl"))
        for (d,rs),row,base in zip(jobs,rows,old,strict=True):
            assert row["uid"]==d["uid"]==base["uid"]
            cases = row["cases"]
            assert [c["image"] for c in cases]==d["digests"]==[r["sha256"] for r in rs]
            for c,b in zip(cases,base["cases"],strict=True):
                assert c["image"]==b["image"] and c["visual"]==b["visual"]
                assert c["arms"]["full"]==b["arms"]["full"]
                for a,v in c["checks"].items():
                    checks.append(dict(model=model,arm=a,n=2,**v))
            status, = {r["status"] for r in rs}
            out = pair(d,cases,h["tokens"])
            groups["all"].append(out)
            groups[status].append(out)
            records.extend(dict(model=model,uid=d["uid"],arm=a,**v) for a,v in out.items())
        for g,values in groups.items():
            metrics.extend(aggregate(model,g,values,h))
        comparisons.extend(paired(model,groups["all"]))
    assert len(checks)==8
    table("phase.csv",metrics)
    table("paired.csv",comparisons)
    table("individual.csv",records)
    save("summary.json",dict(inputs=parents(),pairs=len(jobs),replication=checks,bootstrap=4096))


if __name__=="__main__":
    main()
