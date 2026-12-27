"""DINO55a. Factorial continuity audit under strict R30, T and m14 outcomes."""
from collections import defaultdict
import numpy as np
from common import OUT,expired,parent_file,save
from contrast.score import P
from continuity.cross import PATHS,SETS,N,key,masks,Shift
from continuity.factors import exposure,summarize
from mapfusion.subpixel import SUB
from reexpand.allocation import labels
from reexpand.dense import centers,head
from reexpand.robust import quality_at,fixed_metrics,reduce,block,chances
from reexpand.sensitivity import joint_delta
from reservoir.guard import targets
from reviewpath.cpu import Review
from scorecard import parents,read,table,metric,dump_metrics


COLUMNS=("R30_half2048","R30_micro","R30_fp","pure","pure_coverage","R30_ratio","R30_fpr","R30_cover2048",
         "R30_half512","R30_all_half2048","R30_circle_half","m14","m14_half","roc05","roc05_half",
         "T_half2048","T_micro","T_fp","R30c_half2048","win","tie","R30_tp")
MEANS=("R30_ratio","R30_fpr","m14","m14_half","roc05","roc05_half","half_ratio")


def pairs(raw,pos,tiny):
    sets={"query":[((q,r),(s,r)) for q,s in (("AA","AB"),("BB","BA")) for r in PATHS],
          "ref":[((r,q),(r,s)) for q,s in (("AA","AB"),("BB","BA")) for r in PATHS],
          "matched":[((q,q),(s,s)) for q,s in (("AA","AB"),("BB","BA"))],
          "observed":[(("AA","AA"),("AB","AB"))]}
    for name,choices in sets.items():
        d=[joint_delta(pos,tiny,raw[q],raw[r]) for q,r in choices]
        yield name,{k:np.mean([v[k] for v in d]) for k in d[0]}


def observed(p,job,old,engine):
    cfg=read(job)
    rep=cfg["rep"]
    rows,h,g,meta=block(cfg["control"],p)
    assert cfg["fold"]==0 and cfg["source"] in read(old)["source"]
    assert read(job,p+".json")==dict(meta,observed=meta["ids"]+meta["rest"])
    stop=len(rows)
    sel=slice(16,stop)
    truth=targets(rows[sel])
    pos,tiny=labels(rows[sel])
    model=head(cfg["fit"],p)
    by=[];contrasts=[];groups=[];matched=[];cache={};save_items={}
    with np.load(parent_file(job,p+".npz")) as z,np.load(parent_file(old,p+".npz")) as prev:
        rank=z["rank"].astype(int)
        assert rank.shape==(stop+len(h)+56,784) and (np.sort(rank,axis=1)==np.arange(784)).all()
        for mode in SETS:
            summaries={};raw={};each={}
            names=dict(product=p,rep=rep,mode=mode)
            for q in PATHS:
                for r in PATHS:
                    expired()
                    arm=key(mode,q,r)
                    s,ix,pt,t,near=[z[arm+"."+k] for k in ("s","ix","point","third","near")]
                    np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
                    np.testing.assert_array_equal(pt,centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,t,56,model))
                    u,circle=quality_at(truth,pt[sel],56*SUB,tiny,engine,cache)
                    plan=Shift(rep,N,N,"nested" if q=="AA" else "disjoint")
                    if mode=="strata" and q==r and q in ("AA","AB"):
                        for k,val in (("s",s),("q",u),("circle",circle)):
                            np.testing.assert_array_equal(prev[plan.arm+"."+k],val)
                    w=chances(s[sel],s[-56:],30,2)
                    stats=fixed_metrics(rows,h,g,u,s)
                    stats["R30_circle_half"]=circle[:,1,1]@w
                    summaries[q,r]=stats
                    by.append(dict(arm=rep+"."+arm,product=p,fold=0,positions=plan.positions,pairs=plan.pairs,
                        **{k:stats[k] for k in ("n","normal","tiny","visible")+COLUMNS}))
                    raw[q,r]=s[sel],s[-56:],u[:,1]
                    each[q,r]=np.column_stack((w,u[:,1,1],w*u[:,1,1],u[:,1,2]))
                    save_items[rep+"."+arm+".q"]=u
                    save_items[rep+"."+arm+".s"]=s
            effects=summarize(summaries,COLUMNS)
            for kind,row in effects.items():
                contrasts.append(dict(**names,kind=kind,**row))
            for kind,row in pairs(raw,pos,tiny):
                np.testing.assert_allclose([row["half"],row["fp"],row["micro"]],
                       [effects[kind][k] for k in ("R30_half2048","R30_fp","R30_micro")],atol=1e-10,rtol=0)
                matched.append(dict(**names,kind=kind,**row))
            means={q:np.mean([each[q,r] for r in PATHS],axis=0) for q in PATHS}
            total=0.
            for i,e in exposure(rank[sel],mode,truth,tiny,masks(mode)):
                row=dict(**names,id=rows[16+i]["id"],**e)
                labels_=("bothSeg","early","late","noneSeg")
                vals=[]
                for tag,q in zip(labels_,PATHS if e["A"]>=e["B"] else PATHS[::-1],strict=True):
                    entry=means[q][i]
                    vals.append(entry)
                    for k,v in zip(("alarm","pure","joint","cover"),entry,strict=True):
                        row[tag+"_"+k]=v
                for k,v in zip(("alarm","pure","joint","cover"),(vals[0]-vals[1]-vals[2]+vals[3])/2,strict=True):
                    row["delta_"+k]=v
                total+=row["delta_joint"]
                groups.append(row)
            np.testing.assert_allclose(total,effects["query"]["R30_half2048"],atol=1.e-10)
    np.savez_compressed(OUT/(rep+"."+p+".npz"),**save_items)
    print(rep,p,len(contrasts),len(groups),flush=True)
    return by,contrasts,groups,matched


def pooled(rows,group,exclude=()):
    ix=defaultdict(list)
    for r in rows:
        ix[tuple(r[k] for k in group)].append(r)
    out=[]
    for labels_,d in ix.items():
        v=dict(zip(group,labels_,strict=True))
        v["n"]=len(d)
        for k in d[0]:
            if k in group+exclude+("product",):
                continue
            x=np.asarray([q[k] for q in d])
            v[k]=np.mean(x) if k in MEANS else x.sum()
            if k=="R30_half2048":
                assert [q["product"] for q in d]==list(P)
                v["positive"]=(x>1.e-9).sum()
                v["drop_best"]=x.sum()-x.max()
                v["drop_worst"]=x.sum()-x.min()
        out.append(v)
    return out


def main():
    a,b,old=parents()[:3]
    engine=Review()
    assert [read(x)["rep"] for x in (a,b)]==["mean","phase"]
    raw=[observed(p,j,old,engine) for j in (a,b) for p in P]
    by,terms,exposure_,matched=([row for d in raw for row in d[i]] for i in range(4))
    macro=reduce(by)
    table("macro.csv",macro)
    table("by.csv",by)
    table("terms.csv",pooled(terms,("rep","mode","kind")))
    table("products.csv",terms)
    table("pieces.csv",pooled(matched,("rep","mode","kind")))
    table("pieces_by.csv",matched)
    table("exposure.csv",pooled(exposure_,("rep","mode","group"),("id",)))
    table("items.csv",exposure_)
    dump_metrics([metric("DINO55a2","six-dev",v["arm"],"R30_half",v["R30_half2048"],"items","macro.csv") for v in macro])
    save("summary.json",dict(jobs=[a,b],old=old,arms=len(macro),engine=engine.meta,products=P,n=N,
            columns=COLUMNS,mean_over_products=MEANS,design="B3 rank fixed, query x reference paths. Order query first."))


if __name__=="__main__":
    main()
