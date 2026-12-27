"""C07. Read area, allocation and relative-weight interventions separately."""
import numpy as np
from common import expired,save,read_jsonl,paired,parent_file
from contrast.lm_score import analyze
from evidence.outlier_score import changes
from evidence.verify import groups,mask_cells
from layout.area_weight import ARMS,weights
from scorecard import dump_metrics,metric,parents,read,table


def main():
    raw=[];spatial=[];effects=[];by_product={}
    names=[k+"."+r for k,r in ARMS]+["uniform"]
    for run in parents()[:6]:
        expired()
        cfg=read(run,"design.json")
        p=cfg["product"]
        assert p not in by_product and not cfg["probe"]
        by_product[p]=run
        rows,h,g,ref=groups(p)
        orig=read_jsonl(parent_file(cfg["source"],"predictions.jsonl"))
        pred=read_jsonl(parent_file(run,"predictions.jsonl"))
        paired(orig,rows+h)
        paired(pred,rows+h)
        pos=g["pos"]
        tiny=g["tiny"][pos]
        n=len(rows)
        dev=np.arange(16,n)
        counts=mask_cells([rows[i] for i in pos],14)
        area=[];ids=[]
        for a,b in zip(orig,pred,strict=True):
            assert a["windows"]["hot"]==b["hot"] and sorted(b["hot"]+a["spread"][:45])==b["indices"]
            assert b["score"]["uniform"]["native"]==a["scores"]["uniform"]
            assert b["score"]["zero.all"]["native"]==a["scores"]["hot@49"]
            assert b["score"]["zero.keep"]==b["score"]["zero.all"]
            data=weights(b["indices"],b["hot"],b["id"])
            assert np.allclose(data["area"],b["area"],rtol=0,atol=1e-9)
            area.append(data["area"][np.isin(b["indices"],b["hot"])].sum()/196)
            ids.append(b["hot"])
        hit=np.take_along_axis(counts,np.array(ids)[pos],axis=1).sum(-1)>0
        area=np.array(area)
        spatial.append(dict(product=p,n=len(dev),hot_area=area[dev].mean(),hot_uniform=4/49,
                            hot_min=area[dev].min(),hot_max=area[dev].max(),hit=int(hit.sum()),
                            max_log_error=max(max(r["error"].values()) for r in pred)))
        for head in ["native","head32"]:
            z={k:np.array([v["score"][k][head] for v in pred]) for k in names}
            def compare(a,b):
                delta=z[b]-z[a]
                return dict(product=p,head=head,base=a,arm=b,
                            mean=delta[dev].mean(),neg_shift=delta[g["neg"]].mean(),
                            pos_shift=delta[pos].mean(),win_shift=(delta[g["ix"]]-delta[n:]).mean(),
                            hit_mean=delta[pos][hit].mean(),miss_mean=delta[pos][~hit].mean(),
                            **changes(z[a],z[b],g))
            for key in names:
                raw.append(dict(product=p,head=head,arm=key,**analyze(z[key],g,n)))
                effects.append(compare("zero.all",key))
            for left,right in [("mass.all","area.all"),("normalized.all","area.all"),
                               ("shuffle.all","normalized.all"),("shuffle.keep","normalized.keep"),
                               ("placebo.keep","roi.keep"),("placebo.all","roi.all"),
                               ("normalized.keep","normalized.all"),("roi.keep","roi.all")]:
                effects.append(compare(left,right))
    assert len(by_product)==6
    macro=[];shift=[];measures=[]
    for head in ["native","head32"]:
        for key in names:
            q=[r for r in raw if r["head"]==head and r["arm"]==key]
            assert len(q)==6
            r=dict(head=head,arm=key)
            for k in "n_pos n_neg n_tiny tp micro fp n win tie near_win near_tie".split():
                r[k]=sum(z[k] for z in q)
            for k in "auc_all tiny_roc05 all_roc05 visible_minus_hidden".split():
                r[k]=np.mean([z[k] for z in q])
            macro.append(r)
            measures.append(metric("C07","six-dev",head+"."+key,"macro_auc",r["auc_all"],"fraction","macro.csv"))
            if head=="native":
                print(key,*(round(r[k],4) for k in "auc_all tiny_roc05 micro fp win".split()))
    for head,a,b in dict.fromkeys((r["head"],r["base"],r["arm"]) for r in effects):
        q=[r for r in effects if r["head"]==head and r["base"]==a and r["arm"]==b]
        assert len(q)==6
        r=dict(head=head,base=a,arm=b)
        for k in "mean neg_shift pos_shift win_shift hit_mean miss_mean mae".split():
            r[k]=np.mean([z[k] for z in q])
        for k in "changed tiny_up tiny_down neg_up neg_down".split():
            r[k]=sum(z[k] for z in q)
        shift.append(r)
    table("product.csv",raw)
    table("effects.csv",effects)
    table("paired.csv",shift)
    table("macro.csv",macro)
    table("positions.csv",spatial)
    dump_metrics(measures)
    save("summary.json",dict(index=by_product,queries=506,checked=sum(q["n"]+16 for q in spatial)+172,
                             max_log_error=max(r["max_log_error"] for r in spatial),scope="392 square, 49 rows",
                             main="native. 2-row FP32 projection diagnostic only.",
                             caveat="keep normalizes within current states, not all layers of an unmodified reference"))


if __name__=="__main__":
    main()
