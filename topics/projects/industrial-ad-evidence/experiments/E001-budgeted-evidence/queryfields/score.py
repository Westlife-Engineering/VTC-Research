"""OK01. Score only the six OF01 recognition questions, keeping punctuation and order explicit."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import runpy
import numpy as np

from amend.panel import SETS
from amend.design import LETTERS,questions,spec
from common import expired, parent_file, read_jsonl, save, sha
from queryfields.design import ARMS, CONTROLS, six, CAP, KEYS, TASKS
from queryfields.measure import (analyze,pair_index,pair_stats,rank_draw,
                                  sampling,bounds,MODES,ROLES,VARY)
from scorecard import dump_metrics,metric,parents,read,table


CONTRAST = (("q64","q256"), ("reverse64","q64"), ("repeat256","q64"),
            ("repeat256","q256"), ("slice64","q64"), ("tail64","slice64"))
ALL = (*ARMS,*CONTROLS)


def join(ids):
    panel,asset,oe,of,rid = ids[:5]
    of0,of1 = read(of)["inputs"][1:3]
    h = read(rid)
    assert read(of)["inputs"][0]==panel and read(oe)["inputs"][0]==asset
    assert h["inputs"][:4]==ids[:4] and h["arms"]==ARMS and h["n"]==72
    assert h["cap"]==CAP and h["vocab"]==[319,350,315,360] and len(h["checks"])==12
    assert h["questions"]=={c:six(c) for c in SETS}
    prompts = read(rid,"templates.json")
    prior = {c:t for u in (of0,of1) for c,t in read(u)["questions"].items()}
    for c in SETS:
        assert prior[c]==questions(c)
        for k in KEYS:
            t = prompts[c][k]
            assert t["text"].count(six(c)[k])==1 and t["ids"].count(-200)==1
            assert t["suffix"]==[[i] for i in h["vocab"]]
    for name in ("labels","queries"):
        assert read(panel)[name]==sha(parent_file(panel,name+".jsonl").read_bytes())
    labels = read_jsonl(parent_file(panel,"labels.jsonl"))
    queries = read_jsonl(parent_file(panel,"queries.jsonl"))
    raw = read_jsonl(parent_file(rid,"read.jsonl"))
    assert [(r["category"],r["defect"],r["where"],r["order"]) for r in labels]==list(
                product(SETS,(0,1),(0,1),range(3)))
    assert len(set(r["image"] for r in labels))==len(set(r["ticket"] for r in labels))==72
    text = read(rid,"text.json")
    by = {}
    for d,r in zip(raw,queries,strict=True):
        assert d["ticket"]==r["ticket"] and d["category"]==r["category"] and d["image"]==r["sha256"]
        assert {k:a["k"] for k,a in d["arms"].items()}==ARMS
        assert (d["diff"]==0)==(d["arms"]["q64"]["rep"]==d["arms"]["slice64"]["rep"])
        by[d["ticket"]] = d
    prefix = []
    obs = defaultdict(list)
    for t in labels:
        c = t["category"]
        z = 2*t["defect"]+t["where"]
        d = by[t["ticket"]]
        assert d["category"]==c and t["image"]==d["image"]
        ans = {arm:v["answers"] for arm,v in d["arms"].items()}
        ans.update(blind=text[c]["-1"],gold=text[c][str(z)])
        for arm,x in ans.items():
            assert set(x)==set(KEYS)
            for k,v in x.items():
                assert len(v["scores"])==4 and np.isfinite(v["scores"]).all()
                assert 0<len(v["tokens"])<=CAP and (v["tokens"][-1]==2)==(v["stop"]=="eos")
                assert v["stop"]=="eos" or len(v["tokens"])==CAP
            obs[arm].append(x)
        prefix.append(dict(category=c,ticket=t["ticket"],diff=d["diff"],mean=d["mean"],
            same=sum(ans["q64"][k]["tokens"]==ans["slice64"][k]["tokens"] for k in KEYS)))
    return h,labels,obs,prefix


def groups(cat):
    return [(g,np.asarray([i for i,c in enumerate(cat) if g in ("all",c,SETS[c][0])]))
            for g in ("all","x","y",*SETS)]


def panel_stats(d,cat,codes,arm,tables):
    for g,ix in groups(cat):
        expired()
        head = dict(arm=arm,group=g,images=len(ix))
        for task,tag,bit in VARY:
            i,j = pair_index(cat[ix],codes[ix],bit)
            assert len(i)==len(ix)*3//2
            h,_ = pair_stats(d,task,ix[i],ix[j])
            tables["signal"].append(dict(**head,task=task,vary=tag,**h))
        for mode in MODES:
            p = d["pred"][mode]
            ctx = dict(**head,mode=mode)
            for task in ROLES:
                t = d["truth"][task][ix]
                y = p[task][ix]
                ok = y==t
                row = dict(**ctx,task=task,n=t.size,hit=int(ok.sum()),both=int(ok.all(1).sum()),
                    valid=int((y>=0).sum()),stable=int(((y[:,0]>=0)&(y[:,0]==y[:,1])).sum()),
                    hit0=int(ok[:,0].sum()),hit1=int(ok[:,1].sum()),
                    unique_top=int((d["first"][task][ix]==t).sum()))
                tables["answers"].append(row)
            same = (p["fields"][ix]==p["joint"][ix])&(p["fields"][ix]>=0)
            a = p["fields"][ix]==d["truth"]["fields"][ix]
            b = p["joint"][ix]==d["truth"]["joint"][ix]
            tables["agreement"].append(dict(**ctx,n=a.size,same=int(same.sum()),both=int((a&b).sum()),
                 separate_only=int((a&~b).sum()),joint_only=int((~a&b).sum()),
                 all_six=int((a&b).all(1).sum())))


def lexical(obs,d,arm):
    for task in TASKS:
        for j in (0,1):
            k = task + str(j)
            seq = [a[k] for a in obs]
            raw = [v["raw"].strip() for v in seq]
            bare = d["pred"]["bare"][task][:,j]
            period = d["pred"]["period"][task][:,j]
            t = d["truth"][task][:,j]
            assert ((bare<0)|(period==bare)).all()
            n = spec(k)[3]
            yield dict(arm=arm,task=task,order=j,n=len(seq),bare=int((bare>=0).sum()),
             given_dot=int(((period>=0)&(bare<0)).sum()),invalid=int((period<0).sum()),
             hit=int((bare==t).sum()),hit_dot=int((period==t).sum()),
             cap=sum(a["stop"]=="cap" for a in seq),
             outside=sum(a["tokens"][0] not in [319,350,315,360][:n] for a in seq),
             extra_cd=sum(a["tokens"][0] in [315,360] and n==2 for a in seq),
             **{a:sum(s in (a,a+".") for s in raw) for a in LETTERS})


def compare(arms,cat,codes,tables):
    idx = sampling()
    for arm,base in CONTRAST:
        a,b = arms[arm],arms[base]
        ctx = dict(arm=arm,base=base)
        rank_delta = {}
        for key,tag,bit in VARY:
            ii,jj = pair_index(cat,codes,bit)
            _,a0 = pair_stats(a,key,ii,jj)
            _,b0 = pair_stats(b,key,ii,jj)
            change = a0-b0
            mu = change.mean()
            per = change.reshape(len(SETS),-1).mean(1)
            draws = rank_draw(change,ii,jj,idx)
            rank_delta[key,tag] = mu,draws,per
            tables["shift"].append(dict(**ctx,task=key,vary=tag,**bounds(mu,draws,per)))
        for name,k1,k2 in (("separate","where","kind"),("joint","joint","joint")):
            u,v,w = rank_delta[k1,"place"]
            x,y,z = rank_delta[k2,"type"]
            tables["shift"].append(dict(**ctx,task=name,vary="place_minus_type",**bounds(u-x,v-y,w-z)))
        for mode in MODES:
            changes = {}
            for task in ROLES:
                truth = a["truth"][task]
                x,y = a["pred"][mode][task],b["pred"][mode][task]
                diff = (x==truth).astype(int)-(y==truth).astype(int)
                changes[task] = diff
                lo,hi = np.percentile(diff.sum(1)[idx].sum(1),[2.5,97.5])
                tables["moves"].append(dict(**ctx,task=task,mode=mode,n=x.size,change=int((x!=y).sum()),
                              gain=int((diff>0).sum()),loss=int((diff<0).sum()),net=int(diff.sum()),lo=lo,hi=hi))

            for first,second in (("where","kind"),("joint_where","joint_kind"),("joint","fields")):
                u,v = changes[first],changes[second]
                delta = u-v
                lo,hi = np.percentile(delta.sum(1)[idx].sum(1),[2.5,97.5])
                tables["transfer"].append(dict(**ctx,mode=mode,first=first,second=second,n=u.size,
                 gain_both=int(((u>0)&(v>0)).sum()),loss_both=int(((u<0)&(v<0)).sum()),
                 gain_loss=int(((u>0)&(v<0)).sum()),loss_gain=int(((u<0)&(v>0)).sum()),
                 net_delta=int(delta.sum()),lo=lo,hi=hi))


def main():
    ids = parents()
    tests = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tests/test_queryfields.py"))
    names = [k for k in tests if k.startswith("test_")]
    for k in names:
        tests[k]()
    h,labels,obs,prefix = join(ids)
    cat = np.array([r["category"] for r in labels])
    codes = np.array([r["defect"]*2+r["where"] for r in labels])
    tables = defaultdict(list)
    tables["prefix"] = prefix
    arms = {}
    for arm in ALL:
        d = arms[arm] = analyze(obs[arm],codes)
        for i,t in enumerate(labels):
            for mode in MODES:
                pred = d["pred"][mode]
                tables["responses"].append(dict(arm=arm,mode=mode,category=t["category"],
                 ticket=t["ticket"],code=int(codes[i]),
                 **{k+str(j):int(pred[k][i,j]) for k in (*TASKS,"fields") for j in (0,1)}))
        panel_stats(d,cat,codes,arm,tables)
        tables["lexical"].extend(lexical(obs[arm],d,arm))
    compare(arms,cat,codes,tables)
    for key,rows in tables.items():
        table(key+".csv",rows)
    dump_metrics([metric("queryfields "+r["task"],"mmad",r["arm"],r["mode"],r["hit"],"answers","answers.csv")
                   for r in tables["answers"] if r["group"]=="all"])
    save("summary.json",dict(inputs=ids,n=len(labels),tests=names,seed=2481,reps=4096,
        native=len(h["checks"]),exact=sum(t["match"] for t in h["checks"]),
        peak=max(t["diff"] for t in h["checks"]),max_prefix=max(t["diff"] for t in prefix),
        prefix_exact=sum(t["diff"]==0 for t in prefix),prefix_qa=sum(t["same"] for t in prefix)))


if __name__=="__main__":
    main()
