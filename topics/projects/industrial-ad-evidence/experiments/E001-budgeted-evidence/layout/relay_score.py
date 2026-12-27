"""C08. Does attention reallocation change the response to suspect content?

For each image its reference replacement holds location and context fixed.
Take differences on the actual logits after the same intervention; include the
placebo assignment, unmodified visual share, and one factor at a time.
"""
import numpy as np
from common import expired,save,read_jsonl,paired,parent_file
from contrast.lm_score import analyze
from contrast.score import P
from evidence.outlier_score import changes
from evidence.verify import groups,mask_cells
from scorecard import dump_metrics,metric,parents,read,table

PHASES=("keep","keepSuffix","keepVisual")
METHODS=("normalized","shuffle","roi","placebo")


def main():
    data=[];effects=[];raw={};summary=[];intervals=[]
    for run in parents()[:6]:
        expired()
        cfg=read(run,"design.json")
        p=cfg["product"]
        rows,h,g,ref=groups(p)
        assert ref[0]["id"]==cfg["template"]
        a=read_jsonl(parent_file(cfg["base"],"predictions.jsonl"))
        b=read_jsonl(parent_file(run,"predictions.jsonl"))
        paired(a,rows+h)
        paired(b,rows+h)
        n=len(rows)
        pos,neg=g["pos"],g["neg"]
        cells=mask_cells([rows[i] for i in pos],14)
        roi=np.asarray([a[i]["hot"] for i in pos])
        touched=np.take_along_axis(cells,roi,axis=1).sum(1)>0
        assert p not in raw and touched.any() and (~touched).any()
        raw[p]={}
        for head in ("native","head32"):
            def values(rows,key):
                return np.array([r["score"][key][head] for r in rows])
            z=dict(base=values(a,"zero.all"),zero=values(b,"replace.zero"))
            z["delta"]=z["base"]-z["zero"]
            for region in PHASES:
                for method in METHODS:
                    v=method+"."+region
                    z[v]=values(a,v) if region=="keep" else values(b,"intact."+v)
                    if method in ("roi","placebo"):
                        z["ref."+v]=values(b,"replace."+v)
                        z["delta."+v]=z[v]-z["ref."+v]
            for key,x in z.items():
                stats=analyze(x,g,n)
                data.append(dict(product=p,arm=key,head=head,**stats))
            for region in PHASES:
                for left,right in [("base","roi."+region),("placebo."+region,"roi."+region),
                                   ("shuffle."+region,"normalized."+region),
                                   ("delta","delta.roi."+region),
                                   ("delta.placebo."+region,"delta.roi."+region)]:
                    delta=z[right]-z[left]
                    obj=dict(pair=delta[g["ix"]]-delta[n:],normal=delta[neg],
                             positive=delta[pos],hit=delta[pos][touched],miss=delta[pos][~touched])
                    key=head,left,right
                    raw[p][key]=obj
                    effects.append(dict(product=p,head=head,left=left,right=right,
                                        **{k:v.mean() for k,v in obj.items()},
                                        **changes(z[left],z[right],g)))
    assert set(raw)==set(P)
    for head,left,right in raw[P[0]]:
        d=dict(head=head,left=left,right=right)
        rng=np.random.default_rng(913)
        for label in raw[P[0]][head,left,right]:
            pieces=[];obs=[]
            for p in P:
                v=raw[p][head,left,right][label]
                pieces.append(rng.choice(v,(4096,len(v))).sum(1))
                obs.extend(v.tolist())
            boot=np.sum(pieces,axis=0)/len(obs)
            lo,hi=np.quantile(boot,[.025,.975])
            d.update({label:np.mean(obs),label+"_n":len(obs),label+"_lo":lo,label+"_hi":hi})
        sel=[q for q in effects if (q["head"],q["left"],q["right"])==(head,left,right)]
        for k in ("tiny_up","tiny_down","neg_up","neg_down"):
            d[k]=sum(r[k] for r in sel)
        intervals.append(d)
        if head=="head32" and left.startswith("delta.placebo"):
            print(left,right,*(round(d[k],4) for k in ("pair","pair_lo","pair_hi","hit","normal")))
    metrics=[]
    for head,arm in dict.fromkeys((r["head"],r["arm"]) for r in data):
        q=[r for r in data if (r["head"],r["arm"])==(head,arm)]
        assert len(q)==6
        d=dict(head=head,arm=arm)
        for k in "tp fp micro win tie near_win near_tie".split():
            d[k]=sum(r[k] for r in q)
        for k in "auc_all tiny_roc05 all_roc05 visible_minus_hidden".split():
            d[k]=np.mean([r[k] for r in q])
        summary.append(d)
        if head=="native" and "ref." not in arm:
            print(arm,*(round(d[k],4) for k in "auc_all tiny_roc05 micro fp win".split()))
            metrics.append(metric("C08","six-dev",arm,"macro_auc",d["auc_all"],"fraction","macro.csv"))
    table("macro.csv",summary)
    table("product.csv",data)
    table("effects.csv",effects)
    table("responses.csv",intervals)
    dump_metrics(metrics)
    save("summary.json",dict(source=parents()[:6],n=506,n_aux=172,exposure="C07 followed up on same dev",
                             phases=PHASES,delta="intact minus same coordinates from reference",
                             pair="change in visible minus paired hidden, over 172 pairs",
                             uncertainty="within-product resample 4096, seed 913. Conditional, illustrative only.",
                             position="hit and miss condition on positive masks read during scoring"))


if __name__=="__main__":
    main()
