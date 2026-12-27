"""C06 paired duplicate-mass diagnostic, with separate native and high-precision audits."""
import numpy as np
from common import PRODUCTS,EXPAND,metrics,expired,paired,parent_file,product_rows,read_jsonl,save
from scorecard import parents,read,table,dump_metrics,metric


def compare(z,y):
    return float(np.corrcoef(z,y)[0,1]) if np.std(z)*np.std(y)>1e-10 else None


def main():
    audit,*runs=parents()
    assert read(audit)["regression_pass"] and len(runs)==6
    quality=[];data=[];items=[];checks=[];all_scores={}
    for run in runs:
        expired()
        cfg=read(run,"design.json")
        p=cfg["product"]
        prev=read(cfg["source"],f"scores-{p}-b16.json")
        old={i:j for j,i in enumerate(prev["ids"])}
        s=product_rows(p,"manifest" if p in PRODUCTS else "extension")
        rows=s["ref"][:1]+s["fit"]+s["dev"]
        pred=read_jsonl(parent_file(run,"predictions.jsonl"))
        paired(pred,rows)
        assert cfg["ids"]==[r["id"] for r in pred]
        assert p not in all_scores
        y=np.array([r["label"] for r in s["dev"]],bool)
        tiny=np.array([r["tiny"] for r in s["dev"]],bool)
        assert len(y)+17==len(rows)
        all_scores[p]={}
        for readout in ("native","head32"):
            z={k:np.asarray([r["scores"][k][readout] for r in pred]) for k in pred[0]["scores"]}
            if readout=="native":
                for name in ("uniform72","uniform192"):
                    z[name]=np.r_[0,[prev["scores"][name][old[r["id"]]] for r in rows[1:]]]
                assert np.array_equal(z["uniform72"][1:],z["single.implicit"][1:])
            for length in ("single","replica"):
                gap=abs(z[length+".plain"]-z[length+".implicit"])
                checks.append(dict(product=p,readout=readout,kind=length,n=len(gap),changed=int((gap>0).sum()),
                                   max_abs=gap.max(),mae=gap.mean()))
            base=z["single.plain"]
            unc=z["replica.plain"]-base
            change=z["extra.plain"]-base
            corrected=z["replica.complete"]-base
            iy=slice(17,None)
            _,original=metrics(base[iy],y,tiny,base[1:17])
            for key,v in z.items():
                stat,flags=metrics(v[iy],y,tiny,v[1:17],original)
                quality.append(dict(product=p,head=readout,arm=key,**stat))
                q=v-base
                dev=q[iy]
                rec=dict(product=p,head=readout,arm=key,n=len(y),
                         ref_delta=q[0] if not key.startswith("uniform") else None,fit_delta=q[1:17].mean(),
                         dev_delta=dev.mean(),neg_delta=dev[~y].mean(),pos_delta=dev[y].mean(),
                         median=np.median(dev),mae=abs(dev).mean(),max_abs=max(abs(dev)),
                         agree=int((dev==0).sum()),positive=int((dev>0).sum()),negative=int((dev<0).sum()),
                         corr_rep=compare(dev,unc[iy]),corr_new=compare(dev,change[iy]),
                         n_flips=int((flags!=original).sum()))
                if readout=="native":
                    rec.update(corr_192=compare(dev,(z["uniform192"]-z["uniform72"])[iy]))
                data.append(rec)
            all_scores[p][readout]={k:v[17:].tolist() for k,v in z.items()}
    assert set(all_scores)==set(PRODUCTS+EXPAND)
    total=[]
    for head in ("native","head32"):
        for arm in all_scores[PRODUCTS[0]][head]:
            selected=[r for r in data if (r["arm"],r["head"])==(arm,head)]
            q=[r for r in quality if (r["arm"],r["head"])==(arm,head)]
            assert len(q)==len(selected)==6 and sum(v["n"] for v in selected)==506
            def vec(k):
                return np.concatenate([all_scores[p][head][k] for p in PRODUCTS+EXPAND])
            d=vec(arm)-vec("single.plain")
            b=vec("replica.plain")-vec("single.plain")
            a=vec("extra.plain")-vec("single.plain")
            s=dict(head=head,arm=arm,n=506,mean=d.mean(),mae=abs(d).mean(),p95_abs=np.percentile(abs(d),95),
                   max_abs=abs(d).max(),positive=int((d>0).sum()),negative=int((d<0).sum()),same=int((d==0).sum()),
                   corr_rep=compare(d,b),corr_extra=compare(d,a),macro_auc=np.mean([r["auc"] for r in q]),
                   micro=sum(r["micro"] for r in q),fp=sum(r["fp"] for r in q),
                   flips=sum(r["n_flips"] for r in selected))
            if head=="native":
                s["corr_192"]=compare(d,vec("uniform192")-vec("uniform72"))
            total.append(s)
            if head=="head32":
                items.append(metric("C06","six-dev",arm,"mean_abs_shift",s["mae"],"logit","macro.csv"))
    table("macro.csv",total)
    table("shifts.csv",data)
    table("equivalence.csv",checks)
    table("quality.csv",quality)
    dump_metrics(items)
    save("summary.json",dict(n=506,implicit_checks=2*sum(r["n"] for r in checks if r["kind"]=="single" and r["readout"]=="native"),
                              audit=audit,native_72_equal=602,reference="single.plain (explicit causal 72)",products=6))


if __name__=="__main__":
    main()
