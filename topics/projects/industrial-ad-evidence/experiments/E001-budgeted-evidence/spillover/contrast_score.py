"""MC02. Source-level bootstrap and orthogonal order, header and cue contrasts."""
from collections import defaultdict
import csv
import numpy as np
from common import OUT,parent_file,read_jsonl,save
from scorecard import metric,table,parents,read,dump_metrics
from spillover.score import retrieval,summary,PRODUCT

FIELDS=("joint","both","free","single","main_color","main_quality","main_dominant","cross_color",
        "cross_quality","cross_dominant","cross_red","cross_blue","cross_normal","cross_defective",
        "word_label","word_slot","word_unbound","word_bound","word_quality")
PAIR=(("target","full"),("quiet","full"),("mid","full"),("flip","full"),("outer","null"),
      ("quiet","target"),("mid","target"),("repeat","target"),("tile","target"),
      ("repeat","full"),("tile","full"),("repeat","tile"),("mid","quiet"))
EXTRA={"interaction":{"full":1,"quiet":-1,"outer":-1,"null":1},
       "half_swap":{"full":.5,"flip":-.5},"nonlinear":{"full":.5,"flip":-.5,"outer":-1}}


def assess(job,rows):
    cfg=read(job)
    arms=cfg["arms"]
    events=read_jsonl(parent_file(job,"events.jsonl"))
    old=read_jsonl(parent_file(cfg["old"],"events.jsonl"))
    assert len(events)==len(old)==96
    neutral={}
    pairs=defaultdict(dict)
    for r,t in zip(events,old,strict=True):
        assert {k:v for k,v in r.items() if k!="obs"}=={k:v for k,v in t.items() if k!="obs"}
        obs=r["obs"]
        assert len(obs)==8*len(arms)
        for k,m in obs.items():
            if k.startswith(("full.","target.")):
                assert m==t["obs"][k]
            elif k.startswith("null."):
                assert neutral.setdefault((r["id"],k),m)==m
        pairs[r["product"],r["j"],r["q"]][r["order"]]=obs
    assert len(neutral)==12*8
    coeff=[]

    for r in rows:
        p,j,q,a=(r[k] for k in ("product","j","q","arm"))
        g=pairs[p,j,q]
        total=[]
        for w in cfg["words"]:
            # Raw candidate gap is Left minus Right, independent of source mapping.
            x=np.array([g[o][a+"."+w+"."+c]["gap"] for o in (1,-1) for c in cfg["codes"]])
            M=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]])
            parts=M@x/4
            np.testing.assert_allclose(M.T@parts,x)
            assert np.isclose(r["cross_"+w],parts[-1])
            if a=="null":
                assert parts[2]==parts[3]==0
            total.append(parts)
            coeff.append(dict(product=p,j=j,q=q,arm=a,word=w,
              label=parts[0],slot=parts[1],unbound=parts[2],bound=parts[3],
              abs_label=abs(parts[0]),abs_slot=abs(parts[1]),abs_unbound=abs(parts[2]),abs_bound=abs(parts[3])))
        vals=np.abs(np.stack(total))
        r.update(word_label=vals[:2,0].mean(),word_slot=vals[:2,1].mean(),
                 word_unbound=vals[:2,2].mean(),word_bound=vals[:2,3].mean(),word_quality=vals[2:,3].mean())
    return coeff


def main():
    jobs=parents()[:2]
    assert [read(j)["part"] for j in jobs]==["a","b"]
    pilot=parents()[2]
    assert read(pilot)["part"]=="probe"
    assert read_jsonl(parent_file(pilot,"events.jsonl"))==read_jsonl(parent_file(jobs[0],"events.jsonl"))[:2]
    assert read(pilot,"checks.json")==read(jobs[0],"checks.json")
    cfg=read(jobs[0])
    arms=cfg["arms"]
    rows=[]
    factors=[]
    for j in jobs:
        for k in ("arms","words","protocol","codes"):
            assert read(j)[k]==cfg[k]
        part,_=retrieval(j)
        factors.extend(assess(j,part))
        rows.extend(part)
    assert len(rows)==24*4*len(arms)
    summaries=[summary(a,rows) for a in arms]
    by=[summary(a,rows,p=p) for a in arms for p in PRODUCT]
    for item in summaries+by:
        for k in item:
            if k.startswith("word_"):
                item[k]/=item["n"]
    stat=[]
    for a in arms:
        for w in cfg["words"]:
            seq=[x for x in factors if x["arm"]==a and x["word"]==w]
            assert len(seq)==96
            stat.append(dict(arm=a,word=w,n=len(seq),
                **{k:np.mean([x[k] for x in seq]) for k in seq[0] if k not in ("product","j","q","arm","word")}))
    rng=np.random.default_rng(79001)
    draw=(rng.integers(0,4,size=(4096,6,4))+np.arange(6)[None,:,None]*4).reshape(4096,24)
    def values(a):
        by={(r["product"],r["j"],r["q"]):r for r in rows if r["arm"]==a}
        return np.asarray([[[by[p,j,q][t] for t in FIELDS] for q in range(4)]
            for p in PRODUCT for j in range(4)],float)
    v={a:values(a) for a in arms}
    ci=[]
    def report(arm,ref,u,formula=False):
        values=u.mean(1)
        low,high=np.quantile(values[draw].mean(1),[.025,.975],axis=0)
        for i,k in enumerate(FIELDS):
            binary=k in ("joint","both","free","single")
            if formula and binary:
                continue
            x=u[:,:,i]
            ci.append(dict(arm=arm,ref=ref,field=k,value=x.mean(),lo=low[i],hi=high[i],
                items_plus=(x.mean(1)>0).sum(),items_minus=(x.mean(1)<0).sum(),
                wins=(x>0).sum(),losses=(x<0).sum()))
    for a in arms:
        report(a,"zero",v[a])
    for a,b in PAIR:
        report(a,b,v[a]-v[b])
    for name,parts in EXTRA.items():
        report(name,"formula",sum(w*v[a] for a,w in parts.items()),True)
    for name,data in dict(extended=summaries,contrasts=ci,conditions=by,bias=stat,instances=rows,factor_details=factors).items():
        table(name+".csv",data)
    if len(parents())>4:
        previous=parents()[4]
        for name in ("contrasts","bias"):
            assert (OUT/(name+".csv")).read_bytes()==parent_file(previous,name+".csv").read_bytes()
        for name in ("extended","conditions"):
            with (OUT/(name+".csv")).open() as inp,parent_file(previous,name+".csv").open() as old:
                for x,y in zip(csv.DictReader(inp),csv.DictReader(old),strict=True):
                    for k in x:
                        if k.startswith("word_"):
                            assert np.isclose(float(x[k])*int(x["n"]),float(y[k]))
                        else:
                            assert x[k]==y[k]
    dump_metrics([metric("MC02","six-trainfit",r["arm"],"joint",r["joint"],"item-quadrants","extended.csv")
            for r in summaries if r["arm"]!="null"])
    save("summary.json",dict(jobs=jobs,arms=arms,seed=79001,bootstrap=4096,items=24,pairs=96,exclusions=["null as task"],
            formula=EXTRA,queries=sum(read(j)["queries"] for j in jobs)))


if __name__=="__main__":
    main()
