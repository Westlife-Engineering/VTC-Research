"""I02. Weight interpolation versus averaging heatmaps or standardized image scores."""
from itertools import product
import csv
import numpy as np
from bias.pair_score import summary
from common import expired,save,paired,read_jsonl,parent_file,sha
from contrast.score import load as endpoint,P,NAMES
from evidence.policy import standard
from evidence.verify import groups,mask_cells
from scale.audit import record
from scale.score import alerts,compare
from scorecard import dump_metrics,metric,parents,read,table,roc_weights
from vision.analyze import reduce

DEPTH=(12,16,18,20,23)
SIDES=(392,672)


def load(run,side):
    cfg=read(run,"design.json")
    p=cfg["product"]
    rows,h,g,ref=groups(p)
    assert cfg["taps"]==list(DEPTH) and cfg["references"]==[r["id"] for r in ref]
    log=read_jsonl(parent_file(run,"predictions.jsonl"))
    paired(log,rows+h)
    with np.load(parent_file(run,f"grid{side}.npz"),allow_pickle=False) as f:
        mat,norm=f["maps"],f["norms"]
    assert mat.shape==(len(log),len(DEPTH),(side//28)**2) and norm.shape==(*mat.shape,4)
    assert np.isfinite(mat).all() and np.isfinite(norm).all()
    assert all(sha(x.tobytes()+n.tobytes())==r["sha"][str(side)] for x,n,r in zip(mat,norm,log,strict=True))
    return p,rows,h,g,mat,norm,cfg


def obs(z,g,n):
    a=summary(z[:n],z[n:],**g)
    pos,neg=g["pos"],g["neg"]
    tiny=pos[g["tiny"][pos]]
    b=z[tiny,None]>z[neg]
    a.update(m14=alerts(b,14).mean(),tiny_roc05=roc_weights(z,neg)[tiny].mean())
    return a,dict(beats=b,micro=z[tiny]>a["cut"],fp=z[neg]>a["cut"])


def diff(a,b):
    u,v=a[1]["beats"],b[1]["beats"]
    common=alerts(u&v,14)
    q=dict(m14_loss=(alerts(u,14)-common).sum(),m14_gain=(alerts(v,14)-common).sum())
    for key in ("micro","fp"):
        x,y=a[1][key],b[1][key]
        q[key+"_up"]=int((~x&y).sum())
        q[key+"_down"]=int((x&~y).sum())
    for key in ("m14","auc_all","tiny_roc05","win"):
        q["delta_"+key]=b[0][key]-a[0][key]
    return q


def main():
    index={read(run)["product"]:run for run in parents()[:6]}
    assert set(index)==set(P)
    keys=["3B","mid","7B","meanMap","meanScore"]
    results=[];paired_data=[];info=[];old=None
    for p in P:
        arms={}
        for side in SIDES:
            expired()
            k=2 if side==392 else 6
            name,rows,h,g,mid,norm,cfg=load(index[p],side)
            assert cfg["alpha"]==.5 and name==p
            if old is None:
                old={r["arm"]:r for r in csv.DictReader(parent_file(cfg["root"],"macro.csv").open())}
            a,b=[endpoint(cfg["endpoints"][str(side)][key]) for key in ("3B","7B")]
            counts=mask_cells([rows[i] for i in g["pos"]],side//28)
            assert a[3:5]==b[3:5]==(rows,h)
            n=len(rows)
            for j,depth in enumerate(DEPTH):
                i=NAMES.index(f"b{depth}")
                left,right=a[6][:,i],b[6][:,i]
                mats=dict(zip(keys[:4],[left,mid[:,j],right,.5*(left.astype(float)+right)],strict=True))
                zn=.5*(standard(reduce(left,k))+standard(reduce(right,k)))
                for label in keys:
                    arm=f"{side}.{label}.b{depth}"
                    if label=="meanScore":
                        s,t=obs(zn,g,n)
                        s.update(arm=arm,product=p,k=k,side=side)
                    else:
                        s,t=record(p,side,rows,g,counts,mats[label],arm,k)
                    s.update(depth=depth,method=label)
                    results.append(s)
                    arms[side,label,depth]=s,t
                for label,v in zip(keys[:3],[a[7][:,i],norm[:,j],b[7][:,i]],strict=True):
                    features=v[16:n].reshape(n-16,-1).astype(float)
                    med=np.partition(features,(features.shape[1]-1)//2,axis=1)[:,(features.shape[1]-1)//2]
                    high=(features>10*med[:,None]).mean(1)
                    info.append(dict(product=p,side=side,depth=depth,method=label,
                            max_ratio=(features.max(1)/med).mean(),hot=high.mean(),
                            normal_hot=high[g["neg"]-16].mean(),positive_hot=high[g["pos"]-16].mean()))
        for depth in DEPTH:
            for side in SIDES:
                for key in ["3B","7B","meanMap","meanScore"]:
                    paired_data.append(dict(product=p,side=side,depth=depth,left=key,right="mid",
                                            **diff(arms[side,key,depth],arms[side,"mid",depth])))
            for key in keys:
                paired_data.append(dict(product=p,side="scale",depth=depth,left=key,right=key,
                                        **diff(arms[392,key,depth],arms[672,key,depth])))
    macro=[];metrics=[]
    for side,depth,method in product(SIDES,DEPTH,keys):
        q=[r for r in results if (r["side"],r["depth"],r["method"])==(side,depth,method)]
        assert len(q)==6
        d=dict(arm=q[0]["arm"],side=side,depth=depth,method=method)
        for k in ("micro","tp","fp","win","tie","near_win","near_tie","tiny_hit","tiny_hit_alert","null"):
            if k in q[0]:
                d[k]=sum(r[k] for r in q)
        for k in ("m14","tiny_roc05","auc_all","m14_hit","tiny_pixel"):
            if k in q[0]:
                d[k]=np.mean([r[k] for r in q])
        if method in {"3B","7B"}:
            ref=old[d["arm"]+"."+str(q[0]["k"])]
            for k in ("micro","tp","fp","win","tiny_hit","auc_all","tiny_roc05"):
                assert abs(d[k]-float(ref[k]))<1e-10
        if method in keys[:3]:
            sub=[r for r in info if (r["side"],r["depth"],r["method"])==(side,depth,method)]
            for k in ("max_ratio","hot","normal_hot","positive_hot"):
                d[k]=np.mean([r[k] for r in sub])
        macro.append(d)
        if depth==20:
            print(d["arm"],*(round(d[k],4) for k in "m14 tiny_roc05 auc_all micro fp win".split()),d.get("tiny_hit"))
        metrics.append(metric("I02","six-dev",d["arm"],"m14_tiny",d["m14"],"fraction","macro.csv"))
    effects=[]
    for group in dict.fromkeys((r["side"],r["depth"],r["left"],r["right"]) for r in paired_data):
        q=[r for r in paired_data if (r["side"],r["depth"],r["left"],r["right"])==group]
        assert len(q)==6
        d=dict(zip(("side","depth","left","right"),group))
        for k in "m14_loss m14_gain micro_up micro_down fp_up fp_down delta_win".split():
            d[k]=sum(r[k] for r in q)
        for k in ("delta_m14","delta_auc_all","delta_tiny_roc05"):
            v=np.array([r[k] for r in q])
            d[k]=v.mean()
            if k=="delta_m14":
                loo=(v.sum()-v)/5
                d.update(leave_min=loo.min(),leave_max=loo.max(),positive=int((v>1.e-12).sum()))
        effects.append(d)
    table("product.csv",results)
    table("macro.csv",macro)
    table("effects.csv",effects)
    table("paired.csv",paired_data)
    table("hot.csv",info)
    dump_metrics(metrics)
    save("summary.json",dict(index=index,products=P,depths=DEPTH,n=506,pairs=172,verified=20,
        sides=SIDES,endpoint="Matched full M02 map readout for 3B and 7B. 96 rerun control inputs.",
        meanMap="Average raw distance maps then take k strongest. Two full towers.",
        meanScore="Average separately trainfit-standardized image scores. No localization. Two full towers.",
        mid="Average pre-merger 3B/7B weights, rebuild extra8. One deployed tower."))


if __name__=="__main__":
    main()
