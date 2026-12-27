"""U30. Nested spatial budgets crossed with the original U22 decisions.

All normal scales and cuts are rebuilt separately for each fixed arm.
A query never crosses from one spatial support into another.
"""
from itertools import product
import numpy as np
from common import auc,save,expired
from contrast.score import P
from decision.sequence import ARMS as PREVIOUS,decisions,expected_cost,reference
from earlywin.width import ARMS as WIDTHS,DEPTHS,load
from evidence.policy import standard
from scale.score import alerts
from scorecard import parents,read,table,metric,dump_metrics,roc_weights
from vision.analyze import reduce

ARMS=dict(PREVIOUS)
ARMS.update({f"only{j}":((j,j),()) for j in DEPTHS})
ARMS.update({f"full{a}_{b}":((a,b),()) for a,b in ((12,14),(12,16),(16,18),(8,14))})
SIZES={a:(784 if a=="full" else int(a[-3:])) for a in WIDTHS}
KEYS=("tri12","clip12_100","four_wide","quad","clip16_50","full12_20","only16","only23")


def collect(p,rows,h,g,maps,prior):
    n=len(rows);dev=np.arange(16,n)
    pos,neg=g["pos"],g["neg"]
    tiny=pos[g["tiny"][pos]]
    assert prior["ids"]==[r["id"] for r in rows+h]
    original=prior["plans"]["7B"]
    measurements={};log=dict(ids=prior["ids"],plans={},norm={})
    parts=[]
    for w in WIDTHS:
        width=SIZES[w]
        raw={j:reduce(maps[w,j],2) for j in DEPTHS}
        z={j:standard(s) for j,s in raw.items()}
        log["norm"][w]={j:[x[:16].mean(),x[:16].std()] for j,x in raw.items()}
        assert all(sd>1.e-8 for mu,sd in log["norm"][w].values())
        log["plans"][w]={}
        for arm,(pair,steps) in ARMS.items():
            value=reference(z,pair,steps)
            cut=value[:16].max()
            pred,depth,reads=decisions(z,cut,pair,steps)
            assert np.array_equal(pred,value>cut) and np.isfinite(value).all()
            detail=dict(scores=value.tolist(),cut=cut,depth=depth.tolist(),reads=reads.tolist())
            if w=="full" and arm in original:
                assert detail==original[arm]
            log["plans"][w][arm]=detail
            matched=value[g["ix"]]-value[n:]
            who=g["tiny"][g["ix"]]
            d=dict(product=p,policy=w,rows=width,arm=arm,cut=cut,items=len(dev),normal=len(neg),
                   tp=pred[pos].sum(),micro=pred[tiny].sum(),fp=pred[neg].sum(),
                   win=np.sum(matched>0),tie=np.sum(matched==0),tiny_win=np.sum(matched[who]>0),
                   auc=auc(value[dev],np.isin(dev,pos)),roc05=roc_weights(value,neg)[tiny].mean(),
                   all05=roc_weights(value,neg)[pos].mean(),blocks=depth[dev].sum(),reads=reads[dev].sum(),
                   rows_total=(depth[dev].astype(np.int64)*width).sum(),normal_blocks=depth[neg].sum(),
                   normal_reads=reads[neg].sum(),late=np.sum(depth[dev]==pair[1]))
            d["extra_kv"]=sum((784-width)*np.sum(depth[dev]>=j) for j in (8,16))
            for k,ix in (("pos",pos),("neg",neg)):
                select,rank=expected_cost(z,value,pair,steps,ix,neg,k=="neg")
                d["exp_blocks_"+k]=select.sum()
                d["exp_reads_"+k]=rank.sum()
            signs=value[tiny,None]>value[neg]
            d["m14"]=alerts(signs,14).mean()
            d["all14"]=alerts(value[pos,None]>value[neg],14).mean()
            d["near_win"]=np.sum(matched[g["close"]]>0)
            for j in DEPTHS:
                d[f"stop{j}"]=np.sum(depth[dev]==j)
            assert sum(d[f"stop{j}"] for j in DEPTHS)==len(dev)
            parts.append(d)
            measurements[w,arm]=d,pred,signs
    # Report gains and losses at both the provisional threshold and m14.
    gaps=[]
    for w,arm in product(WIDTHS,KEYS):
        right=measurements[w,arm]
        refs=[(w,"only23"),(w,"only16"),("full",arm),("full","tri12"),("full","only14")]
        if w.startswith("mean"):
            refs.append(("fixed"+w[-3:],arm))
        a,b=ARMS[arm][0]
        if a!=b:
            refs.extend([(w,f"only{a}"),(w,f"full{a}_{b}")])
        for ref in dict.fromkeys(refs):
            if ref==(w,arm):
                continue
            l,x,u=measurements[ref];r,y,v=right
            d=dict(product=p,policy=w,arm=arm,base=ref[0],control=ref[1])
            for k,ix in (("tp",pos),("micro",tiny),("fp",neg)):
                d[k+"_up"]=np.sum(y[ix]&~x[ix]);d[k+"_down"]=np.sum(x[ix]&~y[ix])
            common=alerts(u&v,14)
            d["rescue14"]=(alerts(v,14)-common).sum()
            d["loss14"]=(alerts(u,14)-common).sum()
            for k in ("roc05","all05","m14","all14","win","tie","auc","rows_total","reads","extra_kv"):
                d[k]=r[k]-l[k]
            gaps.append(d)
    return parts,gaps,log


def aggregate(parts,fields):
    def key(r):
        return tuple(r[k] for k in fields)
    q=[]
    for vals in dict.fromkeys(key(r) for r in parts):
        a=[r for r in parts if key(r)==vals]
        assert tuple(r["product"] for r in a)==tuple(P)
        d=dict(zip(fields,vals))
        for k in a[0]:
            if k in ("cut","product") or k in fields:
                continue
            v=np.asarray([r[k] for r in a])
            if k in ("roc05","all05","m14","all14","auc"):
                d[k]=v.mean()
                if k=="m14":
                    loo=(v.sum()-v)/5
                    d["m14_min"],d["m14_max"]=loo.min(),loo.max()
                    if "control" in fields:
                        d["positive"]=np.sum(v>1.e-10)
                        d["negative"]=np.sum(v< -1.e-10)
            else:
                d[k]=v.sum()
        if "items" in d:
            assert d["items"]==506 and d["normal"]==231
            d.update(blocks_mean=d["blocks"]/506,reads_mean=d["reads"]/506,
                     tokens_mean=d["rows_total"]/506,normal_mean=d["normal_blocks"]/231,
                     exp_blocks=(d["exp_blocks_neg"]+d["exp_blocks_pos"])/506,
                     exp_reads=(d["exp_reads_neg"]+d["exp_reads_pos"])/506)
        q.append(d)
    return q


def main():
    k22,u22=parents()[:2]
    index=read(k22)["index"]
    parts=[];changes=[]
    for p in P:
        expired()
        name,rows,h,g,refs,maps=load(index[p])
        assert name==p
        a,b,c=collect(p,rows,h,g,maps,read(u22,p+".json"))
        parts.extend(a);changes.extend(b)
        save(p+".json",c)
    macro=aggregate(parts,("policy","rows","arm"))
    effects=aggregate(changes,("policy","arm","base","control"))
    metrics=[]
    for d in macro:
        if d["arm"] in KEYS:
            name=d["policy"]+"."+d["arm"]
            metrics.append(metric("U30","six-dev",name,"m14",d["m14"],"fraction","macro.csv"))
            print(name,*(round(d[k],4) for k in "blocks_mean reads_mean tokens_mean m14 roc05 auc micro fp win".split()))
    table("macro.csv",macro)
    table("product.csv",parts)
    table("changes.csv",effects)
    table("paired.csv",changes)
    dump_metrics(metrics)
    save("summary.json",dict(source=k22,index=index,u22=u22,policies=WIDTHS,products=P,n=506,keys=KEYS,
         definitions=ARMS,rows=SIZES,
         threshold="Each policy uses its own 16 normal fit values for z and their final maximum for strict alerts.",
         macro="Equal product m14, all14, roc05, all05 and auc. Raw counts and fixed trainfit decisions otherwise.",
         work="Layer-rows exclude full initial patch projection and 784-key global attention. extra_kv counts static background rows read on global layers. Retrieval still dense. Not a timing model.",
         continuous="Only for the always-completed capped score. Early paths return binary decisions."))


if __name__=="__main__":
    main()
