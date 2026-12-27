"""W08. Fixed score rules and correct GT geometry after integer translations."""
import csv
import numpy as np
from common import EXPAND,expired,save,parent_file,sha
from contrast.assets import REVISIONS
from evidence.verify import mask_pixels
from scorecard import parents,read,table,roc_weights
from stability.intervene import ARMS,motions,population
from stability.repeat_score import rank
from stability.shift import probability
from vision.analyze import reduce


def load_maps(run,model,p,seq):
    cfg=read(run)
    assert cfg["model"]==model and cfg["revision"]==REVISIONS[model]
    assert cfg["side"]==672 and cfg["depth"]==23
    meta=cfg["maps"][p]
    assert meta["ids"]==[r["id"] for r in seq]
    assert meta["baseline_max_error"]==0
    arms=ARMS+(("both",) if p=="end_cap" else ())
    assert tuple(meta["arms"])==arms
    x=np.load(parent_file(run,p+".npy"),allow_pickle=False)
    assert sha(x.tobytes())==meta["hash"] and np.isfinite(x).all() and x.shape==(len(seq),len(arms),576)
    return {arm:x[:,i] for i,arm in enumerate(arms)}


def translated(p,seq,arms,offsets):
    inputs=read(offsets,p+".json")[8:]
    assert [r["id"] for r in inputs]==[r["id"] for r in seq]
    result={name:np.zeros((len(seq),576),np.int64) for name in arms}
    for i,r in enumerate(seq):
        if not r["label"]:
            continue
        expired()
        assert r["role"]=="dev"
        y,x=mask_pixels(r["mask_path"],r["mask_sha256"])
        assert len(y)==r["mask_pixels"]>0
        xx=(2*x+1)*672//2048
        yy=(2*y+1)*672//2048
        moves=motions(inputs[i])
        for arm in arms:
            u,v=moves[arm]
            ax,ay=xx+u,yy+v
            valid=(ax>=0)&(ax<672)&(ay>=0)&(ay<672)
            index=(ay[valid]//28)*24+ax[valid]//28
            result[arm][i]=np.bincount(index,minlength=576)
    return result


def product_stats(p,runs,offsets,audit,expected):
    _,seq=population(p)
    maps={model:load_maps(run,model,p,seq) for model,run in zip(("3B","7B"),runs,strict=True)}
    assert list(maps["3B"])==list(maps["7B"])
    truth=translated(p,seq,list(maps["3B"]),offsets)
    pos=np.array([i for i,r in enumerate(seq) if r["label"]])
    tiny=np.array([i for i,r in enumerate(seq) if r["tiny"]])
    neg=np.array([i for i,r in enumerate(seq) if r["role"]=="dev" and not r["label"]])
    assert len(pos)+len(neg)+32==len(seq)
    pixels=np.array([r["mask_pixels"] for r in seq])
    baseline={model:reduce(d["raw"],6) for model,d in maps.items()}
    over={k:v[neg]>v[:32].max() for k,v in baseline.items()}
    common=over["3B"]&over["7B"]
    prior=next(r for r in read(audit)["products"] if r["product"]==p and r["side"]==672)
    assert int(common.sum())==prior["both"]
    assert int(over["3B"].sum())==prior["fp3"] and int(over["7B"].sum())==prior["fp7"]
    data=[]
    alerts=[]
    delta=[]
    for model,m in maps.items():
        origin=baseline[model]
        for arm,x in m.items():
            z=reduce(x,6)
            geo=truth[arm]
            ix=np.argsort(-x,axis=1,kind="stable")[:,:6]
            found=np.take_along_axis(geo,ix,axis=1).sum(1)
            hit=found>0
            weights=roc_weights(z,neg)
            observed=geo.sum(1)
            prob=probability(z,z[neg],16)
            assert abs(probability(z[neg],z[neg],16,same=True).mean()-1/17)<1e-10
            info=dict(product=p,model=model,arm=arm,n_normal=len(neg),n_all=len(pos),n_tiny=len(tiny))
            summary=dict(**info,tiny_auc=rank(z[tiny],z[neg]),all_auc=rank(z[pos],z[neg]),
                         roc05=float(weights[tiny].mean()),all_hit=int(hit[pos].sum()),tiny_hit=int(hit[tiny].sum()),
                         tiny_coverage=float((found[tiny]/pixels[tiny]).mean()),
                         truncated=int((observed[pos]<pixels[pos]).sum()),lost=int((observed[pos]==0).sum()),
                         tiny_dev16=float(prob[tiny].sum()),tiny_dev16_hit=float((prob[tiny]*hit[tiny]).sum()),
                         all_dev16=float(prob[pos].sum()),normal_top=float(z[neg].max()))
            if arm=="raw":
                assert abs(summary["tiny_dev16"]-float(expected[model,p,"dev"]["micro"]))<1e-10
            data.append(summary)
            for group,sel in (("fit",np.arange(16)),("trainfit",np.arange(16,32)),("dev_normal",neg),
                              ("shared",neg[common]),("rest",neg[~common]),("tiny",tiny),("all",pos)):
                diff=z[sel]-origin[sel]
                delta.append(dict(**info,group=group,n=len(diff),down=int((diff<0).sum()),up=int((diff>0).sum()),
                                  mean=float(diff.mean()) if len(diff) else None,
                                  median=float(np.median(diff)) if len(diff) else None))
            for name,idx in (("fit",slice(0,16)),("trainfit",slice(16,32)),("both32",slice(0,32))):
                cut=z[idx].max()
                old=origin[idx].max()
                alarm=z>cut
                fixed=z>old
                initial=origin>old
                rec=dict(**info,threshold=name,cut=float(cut),original=float(old),
                         shared=int(alarm[neg[common]].sum()),shared_fixed=int(fixed[neg[common]].sum()),
                         micro_hit=int((alarm&hit)[tiny].sum()))
                for stat,take in (("fp",neg),("tp",pos),("micro",tiny)):
                    rec[stat]=int(alarm[take].sum())
                    rec[stat+"_fixed"]=int(fixed[take].sum())
                    rec[stat+"_up"]=int((alarm&~initial)[take].sum())
                    rec[stat+"_down"]=int((initial&~alarm)[take].sum())
                    if arm=="raw" and name!="both32":
                        assert rec[stat]==float(expected[model,p,name][stat])
                alerts.append(rec)
    return data,alerts,delta


def main():
    first,last,offsets,w4,w5=parents()
    cohort=read(first)["cohort"]
    assert cohort==read(last)["cohort"] and cohort in ("end_cap","others")
    products=("end_cap",) if cohort=="end_cap" else EXPAND[1:]
    with parent_file(w4,"repeat-product.csv").open() as f:
        expected={(r["tower"],r["product"],r["threshold"]):r for r in csv.DictReader(f) if r["side"]=="672"}
    summaries=[];alerts=[];effects=[]
    for p in products:
        a,b,c=product_stats(p,(first,last),offsets,w5,expected)
        summaries.extend(a)
        alerts.extend(b)
        effects.extend(c)
    table("quality.csv",summaries)
    table("alarms.csv",alerts)
    table("changes.csv",effects)
    combined=[]
    for model in ("3B","7B"):
        for name in sorted({r["arm"] for r in summaries}):
            q=[r for r in summaries if r["model"]==model and r["arm"]==name]
            assert len(q)==len(products)
            row=dict(model=model,arm=name)
            for k in ("n_normal","n_all","n_tiny","tiny_dev16","tiny_dev16_hit","tiny_hit","all_hit","truncated","lost"):
                row[k]=sum(r[k] for r in q)
            for k in ("tiny_auc","all_auc","roc05","tiny_coverage"):
                row[k]=float(np.mean([r[k] for r in q]))
            for field in ("fit","trainfit","both32"):
                part=[r for r in alerts if r["model"]==model and r["arm"]==name and r["threshold"]==field]
                for k in ("micro","fp","micro_hit","shared","shared_fixed"):
                    row[field+"_"+k]=sum(r[k] for r in part)
            combined.append(row)
    table("total.csv",combined)
    save("summary.json",dict(products=products,quality=combined,revisions=REVISIONS,
            scope="development only. Independent calibration and reserved images untouched."))


if __name__=="__main__":
    main()
