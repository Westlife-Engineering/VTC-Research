"""M06. Strong fixed fusions for the 7B 392-square b16 -> b23 policy."""
import itertools
import csv
import numpy as np
from common import expired,parent_file,save
from contrast.cascade import inputs
from contrast.score import P
from evidence.utility import aggregate,evaluate
from evidence.permutation import tail
from scale.score import alerts
from scorecard import dump_metrics,metric,parents,read,table

FIXED={"b12":[12],"b16":[16],"b18":[18],"b20":[20],"b23":[23],
       "b12_16":[12,16],"b12_18":[12,18],"b16_18":[16,18],
       "b12_16_18":[12,16,18],"b16_20":[16,20],"b16_23":[16,23],"b12_20":[12,20]}
ROUTES={"band12_20":(12,20),"band16_23":(16,23)}
DIRECT="band16_23"


def generate(z,part):
    """Rebuild scores and final trainfit threshold after deleting zero, one or two normals."""
    names=(12,16,18,20,23)
    # z may already have a training-only affine normalization. Re-centering
    # and re-scaling removes that normalization up to roundoff.
    scores={}
    tests=len(part)
    for k in names:
        raw=z[f"7B.392.b{k}"]
        mu=raw[part].mean(1)
        std=raw[part].std(1)
        assert (std>1e-8).all()
        scores[k]=(raw[None,:]-mu[:,None])/std[:,None] if part.shape[1]!=16 else raw[None,:]
    never=np.zeros_like(scores[12],bool)
    for key,v in FIXED.items():
        value=sum(scores[k] for k in v)/len(v)
        yield key,value,never
    for label,(a,b) in ROUTES.items():
        first=scores[a]
        threshold=first[np.arange(tests)[:,None],part].max(1)
        go=np.abs(first-threshold[:,None])<=1
        yield label,np.where(go,.5*(first+scores[b]),first),go


def main():
    source,trial=parents()[:2]
    index=read(read(source)["sources"][0])["index"]
    report={r["arm"]:r for r in csv.DictReader(parent_file(trial,"all.csv").open())}
    data=[];deletions=[];paired=[];summary=[]
    for p in P:
        expired()
        d,z=inputs(index,p)
        old=read(source,p+".json")
        assert all(old["z"][k]==v.tolist() for k,v in z.items())
        g=d.group
        pos,neg=g["pos"],g["neg"]
        t=pos[g["tiny"][pos]]
        pred={};call={};base={};actual={}
        for remove in (0,1,2):
            subset=np.array(list(itertools.combinations(range(16),16-remove)))
            assert len(subset)==(1,16,120)[remove]
            slots={}
            for label,score,go in generate(z,subset):
                cut=score[np.arange(len(subset))[:,None],subset].max(1)
                alarm=score>cut[:,None]
                w=tail(score,neg)
                slots[label]=score,go,cut,alarm,w
                if not remove:
                    actual[label]=score[0]
                    pred[label]=score[0].tolist()
                    call[label]=np.flatnonzero(go[0]).tolist()
                    base[label]=alarm[0],go[0]
                    if label in ROUTES:
                        a,b=ROUTES[label]
                        assert call[label]==old["plans"][f"7B.392.b{a}+7B.392.b{b}"]["actions"]
            for label,(score,go,cut,alarm,w) in slots.items():
                init,prev=base[label]
                ref=slots[DIRECT][3]
                delta=alarm!=init[None,:]
                stats=dict(calls=go[:,d.dev].sum(1),call_flips=(go[:,d.dev]!=prev[None,d.dev]).sum(1),
                           micro=alarm[:,t].sum(1),fp=alarm[:,neg].sum(1),roc05=w[:,t].mean(1),
                           micro_flip=delta[:,t].sum(1),fp_flip=delta[:,neg].sum(1),
                           rescue=(ref[:,t]&~alarm[:,t]).sum(1),loss=(~ref[:,t]&alarm[:,t]).sum(1),
                           add=(ref[:,neg]&~alarm[:,neg]).sum(1),clear=(~ref[:,neg]&alarm[:,neg]).sum(1))
                rec=dict(arm=label,product=p,delete=remove,sets=len(subset))
                for key,a in stats.items():
                    rec[key]=a.mean()
                    rec[key+"_min"]=a.min()
                    rec[key+"_max"]=a.max()
                deletions.append(rec)
                if remove:
                    continue
                r=evaluate(d,score[0],go[0],actual["b16"],label)
                beats=score[0,t,None]>score[0,neg]
                compare=actual[DIRECT][t,None]>actual[DIRECT][neg]
                both=alerts(beats&compare,14)
                before=alerts(beats,14)
                after=alerts(compare,14)
                data.append(r)
                paired.append(dict(product=p,arm=label,delta_roc05=slots[DIRECT][4][0,t].mean()-r["macro_tiny"],
                                   m14=before.mean(),delta_m14=(after-before).mean(),
                                   m14_rescue=(after-both).sum(),m14_loss=(before-both).sum(),
                                   **{key:a[0] for key,a in stats.items() if key in ("rescue","loss","add","clear")}))
        save(p+".json",dict(ids=old["ids"],scores=pred,calls=call))
    total=aggregate(data)
    metrics=[]
    for r in total:
        key=r["arm"]
        q=[s for s in paired if s["arm"]==key]
        assert len(q)==6
        for k in ("m14","delta_roc05","delta_m14"):
            v=np.asarray([s[k] for s in q])
            r[k]=v.mean()
            if k.startswith("delta"):
                off=(v.sum()-v)/5
                r[k+"_min"]=off.min()
                r[k+"_max"]=off.max()
        for k in ("m14_rescue","m14_loss","rescue","loss","add","clear"):
            r[k]=sum(s[k] for s in q)
        ref={"band16_23":"7B.392.b16+7B.392.b23/band","band12_20":"7B.392.b12+7B.392.b20/band",
             "b16_23":"7B.392.b16+7B.392.b23/always","b12_20":"7B.392.b12+7B.392.b20/always"}.get(key,"7B.392."+key)
        if ref in report:
            for metric_key in ("micro","fp","win","macro_tiny","auc_all"):
                assert abs(r[metric_key]-float(report[ref][metric_key]))<1.e-10
            r["measured_ms"]=float(report[ref]["mean_ms"])
        print(key,*(round(r[a],4) for a in "macro_tiny m14 auc_all micro fp win rescue loss add clear".split()))
        metrics.append(metric("M06","six-dev",key,"roc05_tiny",r["macro_tiny"],"fraction","macro.csv"))
        for removal in (0,1,2):
            part=[s for s in deletions if s["arm"]==key and s["delete"]==removal]
            agg=dict(arm=key,delete=removal,sets=part[0]["sets"],roc05=np.mean([q["roc05"] for q in part]))
            for k in "calls call_flips micro fp micro_flip fp_flip rescue loss add clear".split():
                agg[k]=sum(q[k] for q in part)
            summary.append(agg)
    table("product.csv",data)
    table("macro.csv",total)
    table("paired.csv",paired)
    table("delete-product.csv",deletions)
    table("delete.csv",summary)
    dump_metrics(metrics)
    save("summary.json",dict(arms=list(FIXED)+list(ROUTES),primary=DIRECT,products=P,n=506,source=source,
                             fixed=FIXED,routes=ROUTES,m05=trial,
                             score="7B 392, top two distances, standardize separately against first 16, unweighted average",
                             contrast="band16_23 minus this arm. tiny_up and neg_up in original metrics vs b16.",
                             delete="recompute all affine scores, initial band, actions and final threshold. No resampling dev.",
                             timing="Only paths already measured in M05 carry a cost."))


if __name__=="__main__":
    main()
