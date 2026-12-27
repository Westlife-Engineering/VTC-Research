"""PH01. Same question and different targets, with the two orders paired."""
from collections import defaultdict

import numpy as np
from common import parent_file,read_jsonl,save
from crossdensity.compare import measure
from identical.freeze import restore
from llavadepth.core import BANDS,names,widths
from llavadepth.shared import oracle,summarize
from scorecard import parents,read,table

ARMS = ("native",*BANDS,"mean")


def per_pair(d, cases, tokens,arms=ARMS):
    assert d["views"][0]["targets"]==d["views"][1]["targets"][::-1]
    gold = np.asarray([[tokens["ABCD".index(t)] for t in q["targets"]] for q in d["views"]]).T
    pred = {a:np.array([r["arms"][a]["top"] for r in cases]) for a in arms}
    assert np.all(pred["none"][0]==pred["none"][1])
    ref = pred["full"]
    changed = ref!=pred["none"]
    results = {}
    for a,p in pred.items():
        m = measure(d["views"],[r["arms"][a] for r in cases],tokens)
        assert m["hits"]==(gold==p).sum()
        results[a] = dict(**m,same=(p==ref).sum(),same_native=(p==pred["native"]).sum(),
                saved=((p==gold)&(ref!=gold)).sum(),lost=((p!=gold)&(ref==gold)).sum(),
                different=changed.sum(),follow=((p==ref)&changed).sum(),follow_none=((p==pred["none"])&changed).sum(),
                induced=((p!=ref)&~changed).sum(),opposite=(p[0]!=p[1]).sum())
    return results


def aggregate(data,arms=ARMS):
    out = []
    def response(a):
        return np.asarray([[r[a]["first_order"],r[a]["swap_order"]] for r in data])
    ref = response("full")
    for a in arms:
        z = response(a)
        same = ((z>0)==(ref>0)) & ((z<0)==(ref<0))
        assert a!="none" or (z==0).all()
        row = dict(pairs=len(data),arm=a,n=len(data)*4,
                   row_layers={"native":576*32,"mean":144*32}.get(a) or sum(widths(a)),
                   mae=np.abs(z-ref).mean(),same_sign_both=same.all(1).sum(),
                   retains_both=((z.min(1)>0)&(ref.min(1)>0)).sum(),
                   strong_both=(z.min(1)>.0625).sum(),
                   retains_strong=((z.min(1)>.0625)&(ref.min(1)>.0625)).sum(),
                   projection=(z*ref).sum()/(ref**2).sum() if ref.any() else "")
        for k in data[0][a]:
            f = np.mean if k in ("evidence","abs_d","first_order","swap_order","bias","mass") else np.sum
            row[k] = f([r[a][k] for r in data])
        out.append(row)
    return out


def contrasts(data,part):
    # Resample whole pairs, keeping the two prompts and both images together.
    rng = np.random.default_rng(20261227)
    picks = rng.integers(len(data),size=(4096,len(data)))
    pairs = [("center","edges"),("drop3","drop2"),("drop3","full"),("band2","mean")]
    if part=="rest":
        pairs.extend([("band1","mean"),("front","center"),("front","back"),("front","drop3")])
    for left,right in pairs:
        def scalar(r,a,k):
            if k=="mae":
                return np.mean([abs(r[a][m]-r["full"][m]) for m in ("first_order","swap_order")])
            return r[a][k]/(4 if k in ("hits","same") else 1)
        for k in ("mae","same","hits","abs_d","sepboth"):
            x = np.asarray([scalar(r,left,k)-scalar(r,right,k) for r in data])
            lo,hi = np.quantile(x[picks].mean(1),[.025,.975])
            yield dict(pairs=len(data),left=left,right=right,metric=k,delta=x.mean(),lo=lo,hi=hi)


def main():
    frozen,*runs = parents()
    seen = set()
    by_id = {}
    groups = defaultdict(list)
    shared = defaultdict(list)
    verify = defaultdict(list)
    for run in runs:
        h = read(run)
        part = h["part"]
        arms = ("native",*names(part),"mean")
        assert h["inputs"][0]==frozen and h["widths"]=={a:list(widths(a)) for a in names(part)}
        assert h["model"]=="LLaVA7" and h["env"]["transformers"]=="4.40.2"
        assert h["tokens"]==read(h["inputs"][2])["tokens"]
        rows = read_jsonl(parent_file(run,"depth.jsonl"))
        assert len(rows)==h["n"]
        for (d,rs),r in zip(restore(frozen,part),rows,strict=True):
            assert d["uid"]==r["uid"] and d["uid"] not in seen
            seen.add(d["uid"])
            cases = r["cases"]
            assert [c["image"] for c in cases]==d["digests"]==[u["sha256"] for u in rs]
            assert len({c["position"] for c in cases})==1
            assert cases[0]["arms"]["none"]==cases[1]["arms"]["none"]
            for c in cases:
                assert tuple(c["arms"])==arms
                for k,v in c["verify"].items():
                    verify[(part,k)].append(v)
                if c["single"]:
                    u,v = c["single"]
                    verify[(part,"single")].append(dict(same=u["top"]+v["top"],
                            choice=max(u["pair"],v["pair"]),max=max(u["max"],v["max"])))
            item = per_pair(d,cases,h["tokens"],arms)
            by_id[d["uid"]] = item
            changes = oracle(cases,h['tokens'],arms)
            status, = {u["status"] for u in rs}
            for g in ("all",status,d["task"]):
                groups[part,g].append(item)
                shared[part,g].append(changes)
                if len(runs)>1:
                    groups["combined",g].append(item)
    assert len(seen)=={1:24,2:129}[len(runs)]
    stats = [dict(part=part,group=g,**row) for (part,g),data in groups.items() for row in aggregate(data,("native",*names(part),"mean"))]
    audit = [dict(part=p,check=k,n=len(v)*2,same=sum(t["same"] for t in v),
                  choice=max(t["choice"] for t in v),max=max(t["max"] for t in v)) for (p,k),v in verify.items()]
    # Keep each pair as one unit in external run storage. The repository tables are grouped.
    table("pair_values.csv",[dict(uid=uid,arm=a,**val) for uid,item in by_id.items() for a,val in item.items()])
    table("shared.csv",[dict(part=p,group=g,**r) for (p,g),data in shared.items()
                        if g in ("all","normal","abnormal") for r in summarize(data,("native",*names(p),"mean"))])
    table("depth.csv",stats)
    table("checks.csv",audit)
    table("paired.csv",[dict(part=p,group=g,**r) for (p,g),data in groups.items()
                        if g in ("all","normal","abnormal") for r in contrasts(data,p)])
    save("summary.json",dict(inputs=parents(),pairs=len(seen),common_arms=ARMS,extra_rest=names("rest")[len(BANDS):]))


if __name__=="__main__":
    main()
