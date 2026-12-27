"""C10. Do the sign of the predicate and the effect of reweighting covary?"""
import csv
import numpy as np
from common import expired,paired,parent_file,read_jsonl,save
from contrast.score import P
from contrast.lm_score import analyze
from evidence.verify import groups,mask_cells
from layout.suffix_score import group,pooled
from scale.score import alerts
from scorecard import dump_metrics,metric,parents,read,table

WORDS=("defective","damaged","normal","flawless","red")
MODES=(0,2,4,15)
DIRECTION={"normal":-1.,"flawless":-1.}


def main():
    src=parents()[:6]
    base=parents()[6]
    old=read(base)
    ctrl={r["head"]:r for r in csv.DictReader(parent_file(base,"effects.csv").open()) if r["arm"]=="delta.full"}
    raw={};observed=[];byproduct=[];indexes={}
    for run in src:
        expired()
        cfg=read(run,"design.json")
        p=cfg["product"]
        c09=cfg["source"]
        indices=cfg["c07"]
        assert cfg["words"]==list(WORDS) and cfg["modes"]==list(MODES) and c09 in old["source"]
        rows,h,g,ref=groups(p)
        n=len(rows)
        assert p not in raw and cfg["template"]==ref[0]["id"]
        indexes[p]=run
        raw[p]={}
        a,b,c=[read_jsonl(parent_file(t,"predictions.jsonl")) for t in (indices,c09,run)]
        for records in (a,b,c):
            paired(records,rows+h)
        assert all(u["control"]==v["score"]["intact.roi"][15] for u,v in zip(c,b,strict=True))
        pos,neg=g["pos"],g["neg"]
        tiny=pos[g["tiny"][pos]]
        counts=mask_cells([rows[i] for i in pos],14)
        hit=np.take_along_axis(counts,np.array([a[i]["hot"] for i in pos]),axis=1).sum(1)>0
        for head in ("native","head32"):
            def fetch(word,key):
                if word==WORDS[0]:
                    return np.array([[r["score"][key][s][head] for s in MODES] for r in b])
                return np.array([[z[head] for z in r["score"][word][key]] for r in c])
            tensor={}
            for word in WORDS:
                z={k:fetch(word,k) for k in b[0]["score"]}
                for rule in ("roi","placebo"):
                    z["delta."+rule]=z["intact."+rule]-z["replace."+rule]
                tensor[word]=z
            def difference(left,right):
                return {k:.5*(tensor[left][k]-tensor[right][k]) for k in tensor[left]}
            tensor["defective_normal"]=difference("defective","normal")
            tensor["damaged_flawless"]=difference("damaged","flawless")
            tensor["defective_red"]=difference("defective","red")
            for word,z in tensor.items():
                sign=DIRECTION.get(word,1.)
                for i,subset in enumerate(MODES):
                    for key in ("intact.roi","delta.roi","intact.placebo","delta.placebo"):
                        if not subset and "placebo" in key:
                            continue
                        value=sign*z[key][:,i]
                        d=analyze(value,g,n)
                        w=alerts(value[tiny,None]>value[neg],14)
                        observed.append(dict(product=p,head=head,predicate=word,subset=subset,value=key,sign=sign,
                                             m14=w.mean(),**d))
                    if subset==0:
                        continue
                    for family in ("delta","intact","replace"):
                        effect=z[family+".roi"][:,i]-z[family+".placebo"][:,i]
                        d=group(effect,g,hit,n)
                        raw[p][head,word,subset,family]=d
                        byproduct.append(dict(product=p,head=head,predicate=word,subset=subset,family=family,
                                              **{k:x.mean() for k,x in d.items()}))
    assert set(indexes)==set(P)
    effects=[];macro=[];metrics=[]
    for head,word,mode,family in raw[P[0]]:
        arm=f"{word}.{mode}.{family}"
        row=pooled(head,arm,[raw[p][head,word,mode,family] for p in P])
        sign=DIRECTION.get(word,1.)
        row.update(predicate=word,subset=mode,family=family,oriented_vh=sign*row["vh"])
        effects.append(row)
        if word=="defective" and mode==15 and family=="delta":
            for key in ("vh","vh_lo","vh_hi","hit","miss","normal"):
                assert abs(row[key]-float(ctrl[head][key]))<1.e-11
        if family=="delta" and head=="native" and mode==15:
            print(word,*(round(row[k],4) for k in ("vh","vh_lo","vh_hi","normal","hit","miss")))
            metrics.append(metric("C10","six-visibility",arm,"raw_vh_logit",row["vh"],"logit","effects.csv"))
    for head,word,subset,key in dict.fromkeys((r["head"],r["predicate"],r["subset"],r["value"]) for r in observed):
        q=[r for r in observed if (r["head"],r["predicate"],r["subset"],r["value"])==(head,word,subset,key)]
        assert len(q)==6
        row=dict(head=head,predicate=word,subset=subset,value=key,sign=q[0]["sign"])
        for k in ("micro","tp","fp","win","tie","near_win","near_tie"):
            row[k]=sum(r[k] for r in q)
        for k in ("m14","tiny_roc05","all_roc05","auc_all","visible_minus_hidden"):
            row[k]=np.mean([r[k] for r in q])
        macro.append(row)
        if head=="native" and subset in (0,15) and key=="intact.roi":
            print(word,subset,*(round(row[k],4) for k in ("auc_all","tiny_roc05","m14","micro","fp","win")))
    table("macro.csv",macro)
    table("effects.csv",effects)
    table("product.csv",observed)
    table("paired.csv",byproduct)
    dump_metrics(metrics)
    save("summary.json",dict(index=indexes,source=base,c09_regression=True,n=506,auxiliary=172,words=WORDS,
       direction="Score tables orient No minus Yes for normal/flawless. Red remains a negative control in raw Yes direction.",
       effects="All intervention effect tables use raw Yes minus No, oriented_vh also shown. Always four replaced suspect rows.",
       combinations="Two predicates use half their raw difference. One prompt for single, two for contrast, double again for delta.",
       uncertainty="4096 within-product pair draws; repeated dev and exploratory analyses."))


if __name__=="__main__":
    main()
