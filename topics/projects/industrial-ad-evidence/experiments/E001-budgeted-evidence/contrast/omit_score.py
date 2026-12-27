"""H07. Exact heatmap and score comparisons after counterfactual omissions."""
import numpy as np
from common import save,paired,parent_file,read_jsonl,sha,expired
from contrast.score import P,NAMES,load
from evidence.verify import groups,mask_cells
from scorecard import dump_metrics,metric,parents,read,table
from support.area import score
from vision.analyze import reduce


def main():
    root,*runs=parents()
    index=read(root)["index"]
    data=[];stats=[]
    for run in runs[:4]:
        cfg=read(run,"design.json")
        size=cfg["model"]
        side=cfg["side"]
        assert set(cfg["products"])==set(P)
        records=read_jsonl(parent_file(run,"predictions.jsonl"))
        assert len(records)==774
        for p in P:
            expired()
            base=index[p][str(side)][size]
            q,s,m,rows,h,g,maps,norms=load(base)
            assert (q,s,m)==(p,side,size)
            refs=groups(p)[3]
            rstat=read(run)["stats"][p]
            assert [r["id"] for r in refs]==rstat["ids"]
            pred=[r for r in records if r["product"]==p]
            paired(pred,rows+h)
            z=np.load(parent_file(run,p+".npy"),allow_pickle=False)
            assert z.shape==(len(pred),len(cfg["arms"]),(side//28)**2)
            assert np.array_equal(z[:,0],maps[:,NAMES.index("b20")])
            assert all(r["sha"]==sha(v.tobytes()) for r,v in zip(pred,z,strict=True))
            k=2 if side==392 else 6
            counts=mask_cells([rows[i] for i in g["pos"]],side//28)
            dev=np.r_[g["pos"],g["neg"]]
            rr=rstat["reference_rate"]
            qr=sum(pred[i]["n"] for i in dev)/len(dev)/(side//14)**2
            stats.append(dict(product=p,size=size,side=side,n=len(dev),reference=rr,query=qr))
            for j,arm in enumerate(cfg["arms"]):
                key=f"{size}.{side}.{arm}"
                x=z[:,j]
                v=reduce(x,k)
                d,obs=score(p,side,rows,g,counts,x,key,k)
                if j==0:
                    old=obs
                    before=v
                diff=abs(v-before)
                d.update(size=size,changed=int(np.count_nonzero(diff[dev])),
                         changed_all=int(np.count_nonzero(diff)),mae=diff[dev].mean(),max_delta=diff.max(),
                         max_fit_delta=diff[:16].max(),map_changed=int((x[dev]!=z[dev,0]).any(1).sum()),
                         cells=(x[dev]!=z[dev,0]).mean(),empty=(x[dev]==-1).mean())
                for key0 in ("micro","fp","hit","both"):
                    d[key0+"_up"]=int((obs[key0]&~old[key0]).sum())
                    d[key0+"_down"]=int((~obs[key0]&old[key0]).sum())
                data.append(d)
    macro=[];metrics=[]
    for key in dict.fromkeys(q["arm"] for q in data):
        part=[q for q in data if q["arm"]==key]
        assert len(part)==6
        r=dict(arm=key)
        for k in "changed map_changed changed_all tp fp micro win tie tiny_hit tiny_hit_alert micro_up micro_down fp_up fp_down hit_up hit_down".split():
            r[k]=sum(v[k] for v in part)
        for k in ("mae","cells","empty","auc_all","tiny_roc05"):
            r[k]=np.mean([v[k] for v in part])
        for k in ("max_delta","max_fit_delta"):
            r[k]=max(v[k] for v in part)
        macro.append(r)
        metrics.append(metric("H07","six-dev",key,"score_changed",r["changed"],"count","macro.csv"))
        print(key,*(round(r[k],5) for k in "map_changed changed changed_all max_delta micro fp tiny_hit tiny_roc05".split()))
    table("products.csv",data)
    table("rates.csv",stats)
    table("macro.csv",macro)
    dump_metrics(metrics)
    save("summary.json",dict(pages=runs[:4],n=506,all_queries=774,lookup="masked, not timed",
                             changed="nonzero absolute change of top-k mean over dev, fit and hidden only in changed_all",
                             k="2 at 392, 6 at 672. Only b20."))


if __name__=="__main__":
    main()
