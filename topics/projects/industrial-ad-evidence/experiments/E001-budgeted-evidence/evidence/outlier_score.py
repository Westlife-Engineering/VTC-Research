"""H04. Matched continuation from the actual layer-18 activation, with placebos."""
import numpy as np
from common import PRODUCTS,EXPAND,expired,paired,parent_file,read_jsonl,save
from bias.pair_score import summary
from bias.exchange_score import exact_lm
from evidence.verify import groups,mask_cells,audit_maps,totals
from scorecard import dump_metrics,metric,parents,read,roc_weights,table
from vision.analyze import reduce


def changes(first,second,g):
    f,b=first,second
    pos=g["pos"]; neg=g["neg"]; tiny=pos[g["tiny"][pos]]
    dev=np.r_[pos,neg]
    delta=abs(f[dev]-b[dev])
    a=f>max(f[:16])
    c=b>max(b[:16])
    out=dict(changed=int((delta!=0).sum()),mae=delta.mean(),p95=np.percentile(delta,95),max_abs=delta.max())
    for label,ix in (("tiny",tiny),("pos",pos),("neg",neg)):
        out[label+"_up"]=int((c[ix]&~a[ix]).sum())
        out[label+"_down"]=int((a[ix]&~c[ix]).sum())
    return out


def main():
    root,*runs=parents()
    gs=read(root)["index"]
    visual=[];lm=[];diff=[];norms=[]
    # Any superseded, failed scoring attempt is retained as the final parent.
    assert len(runs) in (6,7)
    for run in runs[:6]:
        expired()
        cfg=read(run,"design.json")
        p=cfg["product"]
        rows,h,g,ref=groups(p)
        n=len(rows)
        order=rows+h
        prev=exact_lm(gs[p])
        pred=read_jsonl(parent_file(run,"predictions.jsonl"))
        paired(pred,order)
        assert all(r["scores"]["original"]==prev[r["id"]] for r in pred[16:])
        assert cfg["references"]==[r["id"] for r in ref] and cfg["arms"][0]=="original"
        with np.load(parent_file(run,"arrays.npz"),allow_pickle=False) as f:
            x=f["maps"]; length=f["norms"]
        assert x.shape==(len(order),len(cfg["arms"]),2,196) and length.shape==(len(order),5,784)
        assert np.isfinite(length).all() and np.isfinite(x).all()
        ids=g["pos"]; good=g["neg"]
        counts=mask_cells([rows[i] for i in ids],14)
        native=mask_cells([rows[i] for i in ids],28)
        # torch.median in the inference arm chooses the lower of the two middle
        # values for 784 tokens. np.median averages them and changes one index.
        high=length[:,2]>10*np.partition(length[:,2],391,axis=1)[:,391,None]
        other=np.zeros_like(high)
        for j,r in enumerate(pred):
            assert np.flatnonzero(high[j]).tolist()==r["indices"] and len(r["indices"])==len(r["other"])
            other[j,r["other"]]=True
            assert not (high[j]&other[j]).any()
        def spatial(mask):
            return mask.reshape(-1,14,14,2,2).transpose(0,1,3,2,4).reshape(-1,784)
        def fractions(mask):
            return (spatial(mask)[ids]*native).sum(-1)/native.sum(-1)
        overlaps=fractions(high)
        alt=fractions(other)
        for role,j in [("dev",np.r_[ids,good]),("positive",ids),("normal",good)]:
            work=length[j]
            peaks=work.max(-1)/np.maximum(np.median(work,axis=-1),1e-10)
            row=dict(product=p,split=role,objects=len(j),mean_high=float(high[j].sum(1).mean()),
                     min_high=int(high[j].sum(1).min()),max_high=int(high[j].sum(1).max()),
                     cosine=np.mean([v for i in j for v in pred[i]["similarity"]]),
                     **{k:np.median(peaks[:,i]) for i,k in enumerate(cfg["stages"])})
            if role=="positive":
                row.update(mask_hit=int((overlaps>0).sum()),control_hit=int((alt>0).sum()),
                           mask_cover=overlaps.mean(),control_cover=alt.mean())
            norms.append(row)
        first=np.array([r["scores"]["original"] for r in pred])
        for a,arm in enumerate(cfg["arms"]):
            score=np.array([r["scores"][arm] for r in pred])
            metrics=summary(score[:n],score[n:],**g)
            w=roc_weights(score,good)
            metrics["tiny_roc05"]=w[ids[g["tiny"][ids]]].mean()
            lm.append(dict(product=p,arm=arm,**metrics))
            diff.append(dict(product=p,stage="lm",arm=arm,**changes(first,score,g)))
            for j,k in enumerate(cfg["taps"]):
                d=audit_maps(x[:,a,j],rows,g,392,counts=counts)
                visual.append(dict(product=p,side=392,arm=str(k)+"."+arm,**d))
                diff.append(dict(product=p,stage=str(k),arm=arm,
                            **changes(reduce(x[:,0,j],2),reduce(x[:,a,j],2),g)))
    table("norms.csv",norms)
    table("products.csv",visual+lm)
    table("changes.csv",diff)
    total=totals(visual)
    for arm in cfg["arms"]:
        part=[r for r in lm if r["arm"]==arm]
        assert len(part)==6
        counts="n_pos n_neg n_tiny tp fp micro n win tie loss near_n near_win near_tie near_loss tiny_n tiny_win tiny_tie"
        macro="auc_all v_norm h_norm v_h concordance near_concordance tiny_roc05"
        total.append(dict(side=392,arm="lm."+arm,**{k:sum(q[k] for q in part) for k in counts.split()},
                    **{"macro_"+k:np.mean([q[k] for q in part]) for k in macro.split()}))
    items=[]
    for r in total:
        stage,arm=r["arm"].split(".")
        q=[s for s in diff if s["arm"]==arm and s["stage"]==stage]
        assert len(q)==6
        r["mae"]=np.mean([s["mae"] for s in q])
        r["max_abs"]=max(s["max_abs"] for s in q)
        for key in ("changed","tiny_up","tiny_down","neg_up","neg_down","pos_up","pos_down"):
            r[key]=sum(s[key] for s in q)
        if stage in ("20","lm"):
            items.append(metric("H04","six-dev",r["arm"],"macro_MAE_vs_original",r["mae"],
                                "cosine_distance" if stage=="20" else "logprob","macro.csv"))
    table("macro.csv",total)
    dump_metrics(items)
    save("summary.json",dict(original_language_regression=678,original_map_regression=774*2,
                              reference="same arm at fit, query, hidden, memory",n=506,rows=len(total),
                              norm_ratio="per-image max / median, within-product median",
                              mae="product macro over dev queries"))


if __name__=="__main__":
    main()
