"""G09. Is paired local contrast useful for scoring a *single* unseen image?

All differences use the same query and a frozen bank/template; no matched
anomalous counterpart at inference. Score-level fusion uses trainfit z-scores.
"""
import numpy as np
from common import PRODUCTS,EXPAND,expired,save
from scorecard import parents,read,table,roc_weights,metric,dump_metrics
from evidence.verify import groups
from evidence.outlier_score import changes
from bias.pair_score import summary


def normalize(x):
    return (x-x[:16].mean())/max(x[:16].std(),1e-6)


def main():
    src,=parents()
    data=[]
    for p in PRODUCTS+EXPAND:
        rows,h,g,ref=groups(p)
        d=read(src,f"scores-{p}.json")
        assert d["ids"]==[r["id"] for r in rows+h]
        s={k:np.array(z) for k,z in d["scores"].items()}
        scores={k:s[k] for k in ["full","hot@16","hot@49","hot@100","direct16","direct20"]}
        residual={"replace49":s["hot@49"]-s["replace"],
                  "canvas49":s["hot@49"]-s["hot.template"],
                  "difference49":(s["hot@49"]-s["mirror@49"])-(s["hot.template"]-s["mirror.template"]),
                  **{f"mirror{k}":s[f"hot@{k}"]-s[f"mirror@{k}"] for k in [16,49,100]}}
        scores.update(residual)
        for key in list(residual)+["hot@16","hot@49","full","direct20"]:
            scores["direct16+"+key]=(normalize(s["direct16"])+normalize(scores[key]))/2
        for arm,z in scores.items():
            n=len(rows)
            v=summary(z[:n],z[n:],**g)
            neg=g["neg"]
            m=g["pos"][g["tiny"][g["pos"]]]
            w=roc_weights(z,neg)
            baseline=s["direct16"] if "+" in arm else s["hot@49"]
            change=changes(baseline,z,g)
            d=dict(product=p,arm=arm,**v,**change,tiny_roc05=float(w[m].mean()),
                   pos_rate=float(w[g["ix"]].mean()),hidden_rate=float(w[n:].mean()))
            data.append(d)
        save(p+".json",dict(ids=[r["id"] for r in rows+h],scores={k:z.tolist() for k,z in scores.items()}))
    out=[];items=[]
    for key in scores:
        q=[r for r in data if r["arm"]==key]
        assert len(q)==6
        sums="n_pos n_neg n_tiny tp fp micro n win tie near_win near_tie tiny_up tiny_down neg_up neg_down"
        macro="auc_all v_norm h_norm v_h concordance tiny_roc05 pos_rate hidden_rate"
        m=dict(arm=key,ref="direct16" if "+" in key else "hot@49",
               **{k:sum(r[k] for r in q) for k in sums.split()},
               **{"macro_"+k:np.mean([r[k] for r in q]) for k in macro.split()})
        out.append(m)
        items.append(metric("G09","six-dev",key,"macro_tiny_roc05",m["macro_tiny_roc05"],"fraction","macro.csv"))
    table("product.csv",data)
    table("macro.csv",out)
    dump_metrics(items)
    save("summary.json",dict(arms=len(out),source=src,n=506,visibility=172,threshold="trainfit max",
                             paired_eval_only=True,compound="z scores of direct16 and indicated single-image arm"))


if __name__=="__main__":
    main()
