"""NQ01. Paired outcomes, valid inventories and within-part direction contrasts."""
from collections import Counter
from itertools import combinations

import numpy as np

from common import parent_file,read_jsonl,save,sha
from repairqa.design import PARTS,ARMS,KEYS,LETTERS,WORDS,COUNTS,images,targets,qa
from repairqa.decide import decide,logits,ordering,STATES,success
from scorecard import parents,read,table,metric,dump_metrics

METHODS=ARMS+("blind",)
BOOT=4096
SEED=64115
REPORT=("part","level","repair","copy","flip","invert","total","independent","from_level","from_total",
        "job","backwards","hard","constrained","both_jobs","joint_action","joint_part","all_fields")
KEYSET=dict(from_total=("part","total"),from_level=("part","level"),independent=("part","repair"),
            hard=PARTS,constrained=PARTS,job=("job",),backwards=("backwards",),repair=("repair",))


def ingest(panel,run,tests):
    h=read(run)
    p=read(panel)
    assert h["inputs"][0]==panel and h["model"]=="7B" and h["calls"]==193
    assert h["keys"]==list(KEYS) and h["prompts"]==qa() and h["methods"]==list(ARMS)
    assert h["words"]==list(WORDS) and h["cap"]==10 and len(h["checks"])==12
    assert len(set(h["tokens"]))==len(WORDS)
    assert read(tests)["tests"]==8
    blind=read(run,"blind.json")
    truth=parent_file(panel,"review.jsonl")
    assert sha(truth.read_bytes())==p["review"]
    audit=read_jsonl(truth)
    data=[]
    template={}
    rows=images(panel)
    for y,x,r in zip(audit,read_jsonl(parent_file(run,"read.jsonl")),rows,strict=True):
        assert y["ticket"]==r["ticket"]==x["ticket"] and r["sha256"]==x["sha256"]
        assert list(x["arms"])==list(ARMS)
        assert all(x["arms"][k]["content"]==x["meta"][str(side)]["native"]
                   for k,side in (("full",392),("small",196)))
        x["arms"]["blind"]=blind
        t=targets(y["part"],y["delta"])
        assert list(map(int,[t[k] for k in PARTS]))==y["qty"]
        point={}
        for k,a in x["arms"].items():
            n={"full":196,"raster":196,"mean":49,"small":49,"blind":0}[k]
            want=[i for i in range(196) if not i%2 and not (i//14)%2] if k=="mean" else list(range(n))
            assert a["selected"]==want
            assert a["templates"]==template.setdefault(k=="blind",a["templates"])
            assert len(set(a["templates"]))==len(a["text"])==len(a["answers"])==len(KEYS)
            assert all(len(o["scores"])==len(WORDS) and 0<len(o["tokens"])<=h["cap"]
                       and np.isfinite(o["scores"]).all() and (o["stop"]!="cap" or len(o["tokens"])==10)
                       for o in a["answers"])
            raw=dict(zip(KEYS,a["answers"],strict=True))
            parsed,answer,sign,scores=decide(raw)
            hit=success(parsed,answer,t)
            hit.update(flip=bool(parsed["repair"] and parsed["copy"] and parsed["repair"]!=parsed["copy"]),
                       invert=hit["repair"] and hit["copy"],
                       both_jobs=hit["job"] and hit["backwards"],
                       joint_part=answer["job"].endswith(" "+t["part"]),
                       joint_action=answer["job"].startswith(t["repair"]+" "),
                       all_fields=hit["independent"] and hit["level"] and hit["copy"])
            assert set(hit)==set(REPORT)
            assert hit["hard"]==all(parsed[q]==t[q] for q in PARTS)
            for q in ("repair","copy","level","total"):
                assert hit[q]==(parsed[q]==t[q])
            score=logits(raw,"part")
            point[k]=dict(raw=raw,ans=answer,hit=hit,parsed=parsed,sign=sign,
                          part=np.array([score[a] for a in LETTERS]),scores=scores,n=n,
                          text=dict(zip(KEYS,a["text"],strict=True)))
        data.append(dict(part=y["part"],delta=y["delta"],old=y["mf"] or y["mu"],truth=t,point=point,
                         repair=sum(bool(m["repair"]) for m in x["meta"].values())))
    assert len(data)==48 and sum(d["old"] for d in data)==4
    return data,h


def one(d,key):
    return d["point"][key]


def tally(data):
    answers=[]
    detail=[]
    bills=[]
    for arm in METHODS:
        for name in ("all","outside",*PARTS,"missing","extra"):
            g=[d for d in data if name in ("all",d["part"],"missing" if d["delta"]<0 else "extra")
               or name=="outside" and not d["old"]]
            v=[one(d,arm) for d in g]
            valid=lambda k:sum(bool(z["ans"][k]) for z in v)
            row=dict(panel=name,arm=arm,n=len(g),**{k:sum(z["hit"][k] for z in v) for k in REPORT})
            row.update(hard_allowed=valid("hard"),constrained_allowed=valid("constrained"),
                job_allowed=valid("job"),orders_agree=sum(bool(z["ans"]["job"] and z["ans"]["job"]==z["ans"]["backwards"]) for z in v),
                direct_add=sum(z["parsed"]["repair"]=="Add" for z in v),
                job_add=sum(z["ans"]["job"].startswith("Add ") for z in v),
                hard_and_job=sum(z["hit"]["hard"] and z["hit"]["job"] for z in v),
                level_and_repair=sum(z["hit"]["level"] and z["hit"]["repair"] for z in v),
                independent_and_job=sum(z["hit"]["independent"] and z["hit"]["job"] for z in v))
            assert row["both_jobs"]<=min(row["job"],row["backwards"])
            assert row["both_jobs"]==sum(z["parsed"]["job"]==d["truth"]["job"] and
                         z["parsed"]["backwards"]==d["truth"]["backwards"] for d,z in zip(g,v))
            row.update(low=sum(z["parsed"]["level"]=="Low" for z in v),
                       copy_add=sum(z["parsed"]["copy"]=="Add" for z in v))
            answers.append(row)
            if name!="all":
                continue
            for k in KEYS:
                target=[d["truth"][k] for d in g]
                actual=[z["parsed"][k] for z in v]
                if k in ("part","level","repair","copy","job","backwards","total"):
                    assert row[k]==sum(w==s for w,s in zip(actual,target))
                detail.append(dict(arm=arm,question=k,n=len(g),valid=sum(bool(w) for w in actual),
                     hit=sum(w==s for w,s in zip(actual,target)),majority=max(Counter(target).values()),
                     unique=len(set(actual)-{""}),mode_n=max(Counter(actual).values()),
                     cap=sum(z["raw"][k]["stop"]=="cap" for z in v)))
            for method,qs in KEYSET.items():
                cost=dict(arm=arm,method=method,reads=len(qs),per_image=len(qs)*v[0]["n"],images=len(g),
                          text=sum(z["text"][q] for z in v for q in qs),
                          generated=sum(len(z["raw"][q]["tokens"]) for z in v for q in qs),
                          hit=row[method])
                bills.append(cost)
    return answers,detail,bills


def group(data):
    groups={(name,v):np.array([i for i,d in enumerate(data) if d["part"]==name and d["delta"]==v])
             for name,v in STATES}
    assert all(len(g)==6 for g in groups.values())
    rng=np.random.default_rng(SEED)
    sample={k:rng.choice(ix,(BOOT,len(ix))) for k,ix in groups.items()}
    return groups,sample


def compare(data,idx):
    rows=[]
    for start,end in (("full","mean"),("mean","raster"),("mean","small"),("full","raster")):
        for k in REPORT:
            a,b=[np.array([int(one(d,j)["hit"][k]) for d in data]) for j in (start,end)]
            change=b-a
            lo,hi=np.percentile(change[idx].sum(1),[2.5,97.5])
            rows.append(dict(base=start,arm=end,measurement=k,old=a.sum(),new=b.sum(),
                         gain=(change==1).sum(),loss=(change==-1).sum(),change=change.sum(),lo=lo,hi=hi))
    return rows


def rate(scores,groupa,groupb):
    delta=scores[groupb][...,None,:]-scores[groupa][...,:,None]
    return ((delta>0)+.5*(delta==0)).mean((-2,-1))


def rank(data,groups,sample):
    rows=[]
    def calc(k,b,entries):
        point=np.array([rate(z,groups[i],groups[j]) for i,j,z in entries])
        obs=np.mean([rate(z,sample[i],sample[j]) for i,j,z in entries],0)
        assert obs.shape==(BOOT,)
        lo,hi=np.percentile(obs,[2.5,97.5])
        rows.append(dict(arm=k,quantity=b,panel="all",pairs=36*len(entries),
                          auc=point.mean(),lo=lo,hi=hi))
        if len(entries)==4:
            for (i,j,z),auc in zip(entries,point):
                assert auc==ordering(z[groups[i]],z[groups[j]]).mean()
                rows.append(dict(arm=k,quantity=b,panel=i[0],pairs=36,auc=auc))
        return obs,point.mean()
    pairs=[]
    cache={}
    for arm in METHODS:
        v=[one(d,arm) for d in data]
        for m in ("level","repair","copy","job","total"):
            z=np.array([w["sign"][m] for w in v])
            cache[arm,m]=calc(arm,m,[((p,-1),(p,1),z) for p in PARTS])
        for task,cols in (("part","part"),("backwards","backwards")):
            u=np.stack([w["part"] for w in v]) if cols=="part" else np.array([
              [logits(w["raw"],cols)[c] for c in LETTERS] for w in v])
            entries=[((PARTS[i],s),(PARTS[j],s),u[:,j]-u[:,i]) for i,j in combinations(range(4),2) for s in (-1,1)]
            cache[arm,task]=calc(arm,task,entries)
    for start,end in (("full","mean"),("mean","raster"),("mean","small")):
        for k in ("level","repair","copy","job","total","part","backwards"):
            a,u=cache[start,k]
            b,v=cache[end,k]
            lo,hi=np.percentile(b-a,[2.5,97.5])
            pairs.append(dict(base=start,arm=end,quantity=k,delta=v-u,lo=lo,hi=hi))
    for arm in METHODS:
        for a,b in (("level","repair"),("total","repair"),("repair","copy")):
            z,u=cache[arm,a]
            t,v=cache[arm,b]
            lo,hi=np.percentile(t-z,[2.5,97.5])
            pairs.append(dict(base=a,arm=b,quantity=arm,delta=v-u,lo=lo,hi=hi))
    return rows,pairs


def main():
    ids=parents()
    data,h=ingest(*ids[:3])
    g,s=group(data)
    a,q,t=tally(data)
    ordered,diff=rank(data,g,s)
    for name,values in (("repair",a),("tasks",q),("cost",t),("rank",ordered),("rankdiff",diff),
                        ("moves",compare(data,np.column_stack(list(s.values()))))):
        table(name+".csv",values)
    dump_metrics([metric("mmad.repair","mmad",row["arm"],"joint",row["job"],"count","repair.csv")
                  for row in a if row["panel"]=="all"])
    save("summary.json",dict(inputs=ids,groups=len(g),n=len(data),draws=BOOT,seed=SEED,
        repairs=sum(d["repair"] for d in data),first_err=max(c["diff"] for c in h["checks"]),
        vocabulary_err=max(c["pair"] for c in h["checks"]),native=sum(c["native"] for c in h["checks"]),
        top_match=sum(c["top_match"] for c in h["checks"])))


if __name__=="__main__":
    main()
