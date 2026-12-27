"""NG01. Pair-level decomposition, checks against both original MU menu orders."""
import csv
import numpy as np
from transformers import AutoProcessor
from common import expired,parent_file,read_jsonl,save,sha
from engine import WEIGHTS,verify_assets
from identical.freeze import LIMIT,restore
from identical.grade import contrast
from lexicalqa.parts import measure
from lexicalqa.read import ARMS,prior
from multitask.grade import bootstrap
from scorecard import dump_metrics,metric,parents,read,table


def collect():
    frozen,source,pilot,rest,mu,geo,first,last,tests=parents()[:9]
    assert read(tests)["tests"]==5
    assert read(mu)["inputs"]==[pilot,rest]
    assert read(source)["digest"]==sha(parent_file(source,"inventory.jsonl").read_bytes())
    assert read(geo)["locked"]==sha(parent_file(geo,"locked.jsonl").read_bytes())
    core={r["uid"]:r["summary"]["core"] for r in read_jsonl(parent_file(geo,"locked.jsonl"))}
    assert len(core)==40 and sum(core.values())==19
    previous=prior(frozen,(pilot,rest))
    tokens=read(pilot)["tokens"]
    assert tokens==read(rest)["tokens"]
    verify_assets()
    tok=AutoProcessor.from_pretrained(WEIGHTS,local_files_only=True,use_fast=False).tokenizer
    runs={}
    for part,j in enumerate((first,last)):
        cfg=read(j)
        assert cfg["model"]=="3B" and cfg["pilot"]==(part==0) and cfg["inputs"][:6]==parents()[:6]
        for z in read_jsonl(parent_file(j,"records.jsonl")):
            assert z["uid"] not in runs
            runs[z["uid"]]=(z,part==0)
    assert len(runs)==129 and read(first)["repairs"]+read(last)["repairs"]==read(mu)["repair"]
    jobs=[]
    for (d,_),z in zip(restore(frozen),read_jsonl(parent_file(source,"inventory.jsonl")),strict=True):
        uid=d["uid"]
        data,early=runs.pop(uid)
        t=z["info"]
        assert uid==z["uid"] and t["pilot"]==early and data["images"]==d["digests"]
        assert data["prompt"]==sha(z["chat"].encode())
        ids=z["ids"]
        lens=list(map(len,ids))
        periods=[len(seq)>1 and tok.decode(seq[-1:]).strip() in (".","?","!") for seq in ids]
        assert sum(periods)<=t["period"]
        n=t["common"]
        groups=["all",d["task"],"normal" if d["task"] in ("object","analysis") else "defect",
                "shared" if n else "distinct","equal" if t["equal"] else "unequal",
                "same" if t["raw"] else "permuted","pilot" if early else "rest"]
        if d["task"]=="loc":
            groups.extend(["core" if core[uid] else "other_loc","loc_shared" if n else "loc_distinct"])
        for k in ("single","multiword","tail","period"):
            if t[k]:
                groups.append(k)
        assert len(groups)==len(set(groups))
        arms={}
        assert data["arms"]["full"]["length"]-data["arms"]["mean"]["length"]==147
        for arm,v in data["arms"].items():
            assert v["width"]==max(lens)
            paths=v["paths"]
            measures=measure(paths,lens,n,periods)
            letter=contrast(d,dict(cases=previous[uid]),arm,tokens)
            matching=[r[i]["pred"][:-1]==ids[i] for i,r in enumerate(paths)]
            complete=[m and r[i]["pred"][-1]==151645 for i,(r,m) in enumerate(zip(paths,matching))]
            aux=dict(start=sum(r[i]["pred"][0]==ids[i][0] for i,r in enumerate(paths)),
                     fork=sum(r[i]["pred"][n]==ids[i][n] for i,r in enumerate(paths)),
                     exact=sum(matching),complete=sum(complete),
                     lowrank=sum(r[i]["rank"][n]>100 for i,r in enumerate(paths)))
            arms[arm]=(measures,letter,aux)
        jobs.append((t,groups,arms,sum(periods)))
    assert len(jobs)==129 and not runs
    with parent_file(mu,"reading.csv").open() as f:
        checked=0
        for row in csv.DictReader(f):
            if row["arm"] not in ARMS:
                continue
            match=[o[row["arm"]][1] for _,g,o,_ in jobs if row["task"] in g]
            assert len(match)==int(row["n"])
            for name in ("hits","four","robust","sepboth","sep","both","valid"):
                assert sum(x[name] for x in match)==int(row[name])
            assert np.isclose(np.mean([x["evidence"] for x in match]),float(row["evidence"]),rtol=0,atol=1e-12)
            checked+=1
        assert checked==14
    return jobs


def stats(v,ix):
    lo,hi=np.percentile(v[ix].mean(1),[2.5,97.5])
    return dict(d=v.mean(),lo=lo,hi=hi,median=np.median(v),positive=(v>0).sum(),zero=(v==0).sum(),
                negative=(v<0).sum(),above02=(v>.02).sum(),below02=(v<-.02).sum())


def main():
    jobs=collect()
    statistics,aligned,transitions,paired,items,metrics=[],[],[],[],[],[]
    for t,g,arms,_ in jobs:
        for arm,(q,m,a) in arms.items():
            items.append(dict(**t,core="core" in g,arm=arm,**{k+"_"+v:d[v] for k,d in q.items() for v in d},
                              **{"mu_"+k:v for k,v in m.items()},**a))
    for group in dict.fromkeys(g for _,groups,_,_ in jobs for g in groups):
        expired()
        chosen=[row for row in jobs if group in row[1]]
        ix=bootstrap([t["task"]+"/"+t["source"] for t,*_ in chosen])
        n=len(chosen)
        diffs={}
        for arm in ARMS:
            values=[o[arm] for _,_,o,_ in chosen]
            detail=dict(group=group,arm=arm,n=n)
            d={k:np.array([q[k]["d"] for q,m,a in values]) for k in values[0][0]}
            d["letter"]=np.array([m["evidence"] for q,m,a in values])
            diffs[arm]=d
            stable=np.array([bool(m["sepboth"]) for q,m,a in values])
            four=np.array([bool(m["four"]) for q,m,a in values])
            hits=np.array([m["hits"] for q,m,a in values])
            for key in values[0][0]:
                fields={k:sum(q[key][k] for q,m,a in values) for k in ("both","reversed","correct","equal")}
                statistics.append(dict(**detail,part=key,**stats(d[key],ix),**fields,
                                       bias=np.mean([q[key]["bias"] for q,m,a in values])))
                if key not in ("text","first","per"):
                    continue
                pos=d[key]>0
                both=np.array([bool(q[key]["both"]) for q,m,a in values])
                aligned.append(dict(**detail,part=key,positive=pos.sum(),both=both.sum(),
                         mu_d=d["letter"].mean(),mu_positive=(d["letter"]>0).sum(),
                         mu_stable=stable.sum(),mu_robust=sum(m["robust"] for q,m,a in values),
                         mu_four=four.sum(),mu_hits=hits.sum(),pos_mu_pos=(pos&(d["letter"]>0)).sum(),
                         pos_mu_stable=(pos&stable).sum(),pos_mu_four=(pos&four).sum(),
                         pos_mu_hits=hits[pos].sum(),both_mu_four=(both&four).sum()))
            pos=d["text"]>0
            begin=d["first"]>0
            transitions.append(dict(**detail,first=begin.sum(),text=pos.sum(),retained=(pos&begin).sum(),
                        gained=(pos&~begin).sum(),lost=(begin&~pos).sum(),suffix=(d["tail"]>0).sum(),
                        suffix_negative=(d["tail"]<0).sum(),periods=sum(r[3] for r in chosen),
                        **{"flip_"+k:((d[k]>0)!=pos).sum() for k in ("per","specific","with_end","strip")},
                        **{k:sum(a[k] for q,m,a in values) for k in values[0][2]}))
            if group in ("all",*LIMIT):
                metrics.append(metric("mmad.lexical."+group,"mmad","3B."+arm,
                                      "positive_text",pos.sum(),"count","statistics.csv"))
        for k,x in diffs["full"].items():
            y=diffs["mean"][k]
            change=y-x
            delta=(y>0).astype(int)-(x>0).astype(int)
            lo,hi=np.percentile(delta[ix].sum(1),[2.5,97.5])
            low,high=np.percentile(change[ix].mean(1),[2.5,97.5])
            paired.append(dict(group=group,part=k,n=n,full=x.mean(),mean=y.mean(),delta=change.mean(),
                      lo=low,hi=high,full_pos=(x>0).sum(),mean_pos=(y>0).sum(),up=(delta>0).sum(),
                      down=(delta<0).sum(),net=delta.sum(),net_lo=lo,net_hi=hi))
    for name,rows in (("statistics",statistics),("alignment",aligned),("transitions",transitions),
                      ("paired",paired),("items",items)):
        table(name+".csv",rows)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=parents(),items=len(jobs),bootstrap=4096,seed=2481,mu_matches=14,
                             periods=sum(j[3] for j in jobs),model="3B"))


if __name__=="__main__":
    main()
