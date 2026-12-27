"""G08. Unpaired inference evaluated against labelled objects and paired NG controls."""
import numpy as np
from common import PRODUCTS,EXPAND,expired,paired,parent_file,read_jsonl,save
from bias.pair_score import summary
from bias.exchange_score import exact_lm
from evidence.verify import load_map,mask_cells
from evidence.outlier_score import changes
from scorecard import dump_metrics,metric,parents,read,roc_weights,table
from vision.analyze import reduce


def main():
    from bias.exchange import propose
    from layout.single import spread_order
    ctrl,*jobs=parents()
    original=read(ctrl)["index"]
    data=[];effect=[]
    for run in jobs:
        expired()
        cfg=read(run,"design.json")
        p,side,rows,h,g,names,maps=load_map(cfg["parent"])
        assert (p,side)==(cfg["product"],392)
        pred=read_jsonl(parent_file(run,"predictions.jsonl"))
        paired(pred,rows+h)
        lm=exact_lm(original[p])
        score={k:np.array([r["scores"][k] for r in pred]) for k in pred[0]["scores"]}
        assert np.array_equal(score["full"][16:],[lm[r["id"]] for r in pred[16:]])
        heat=maps[:,names.index("16.raw.eight")]
        for i,r in enumerate(pred):
            assert (r["windows"],r["translated"])==propose(heat[i],heat[i])
            assert r["spread"]==spread_order(r["windows"])
        score["direct16"]=reduce(heat,2)
        score["direct20"]=reduce(maps[:,names.index("20.raw.eight")],2)
        pos,neg=g["pos"],g["neg"]
        tiny=pos[g["tiny"][pos]]
        n=len(rows)
        counts=mask_cells([rows[i] for i in pos],14)
        ix={where:np.array([pred[i]["windows"][where] for i in pos]) for where in ("hot","mirror")}
        hit={k:np.take_along_axis(counts,v,1).sum(1)>0 for k,v in ix.items()}
        for key,z in score.items():
            val=summary(z[:n],z[n:],**g)
            w=roc_weights(z,neg)
            is_tiny=g["tiny"][pos]
            val.update(tiny_roc05=w[tiny].mean(),all_roc05=w[pos].mean(),
                       hot_hit=int(hit["hot"].sum()),hot_mirror=int(hit["mirror"].sum()),
                       tiny_hit=int(hit["hot"][is_tiny].sum()),tiny_mirror=int(hit["mirror"][is_tiny].sum()),
                       tiny_roi_tp=int(((z[tiny]>val["cut"])&hit["hot"][is_tiny]).sum()),
                       tiny_roi_roc05=float((w[tiny]*hit["hot"][is_tiny]).mean()))
            d=changes(score["full"],z,g)
            data.append(dict(product=p,arm=key,**val,**d))
        control_pairs=[("hot@49","full"),("hot@49","uniform"),("hot@49","mirror@49"),
                       ("hot@49","replace"),("hot@49","hot.late"),("hot.template","mirror.template"),
                       ("hot@16","mirror@16"),("hot@100","mirror@100"),("hot@16","hot@100")]
        for a,b in control_pairs:
            x,y=score[a],score[b]
            delta=x-y
            out=dict(product=p,arm=a,base=b,**changes(y,x,g),normal_delta=delta[neg].mean(),
                     hit_delta=delta[pos][hit["hot"]].mean(),miss_delta=delta[pos][~hit["hot"]].mean(),
                     paired_delta=(delta[g["ix"]]-delta[n:]).mean(),
                     wins=int(((x[g["ix"]]>x[n:])&(y[g["ix"]]<=y[n:])).sum()),
                     losses=int(((x[g["ix"]]<=x[n:])&(y[g["ix"]]>y[n:])).sum()))
            effect.append(out)
        save(f"scores-{p}.json",dict(ids=[r["id"] for r in rows+h],scores={k:v.tolist() for k,v in score.items()}))
    out=[];items=[]
    for arm in score:
        q=[d for d in data if d["arm"]==arm]
        assert len(q)==6 and set(r["product"] for r in q)==set(PRODUCTS+EXPAND)
        sums="n_pos n_neg n_tiny tp fp micro n win tie near_win near_tie near_n tiny_up tiny_down neg_up neg_down hot_hit hot_mirror tiny_hit tiny_mirror tiny_roi_tp"
        macro="auc_all v_norm h_norm v_h concordance all_roc05 tiny_roc05 tiny_roi_roc05"
        r=dict(arm=arm,**{k:sum(z[k] for z in q) for k in sums.split()},
               **{"macro_"+k:np.mean([z[k] for z in q]) for k in macro.split()})
        out.append(r)
        items.append(metric("G08","six-dev",arm,"macro_auc",r["macro_auc_all"],"fraction","macro.csv"))
    table("product.csv",data)
    table("macro.csv",out)
    table("effects.csv",effect)
    dump_metrics(items)
    save("summary.json",dict(n=506,hidden=172,arms=len(out),origin="single query b16 heat, no pair",
                            baseline="full K196",lm_checks=678,localization="predicted hot ROI, not all K rows"))


if __name__=="__main__":
    main()
