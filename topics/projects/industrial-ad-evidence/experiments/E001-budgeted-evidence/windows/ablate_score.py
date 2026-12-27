"""Context fidelity and fixed-cutoff changes, then independent fit-only recalibration."""
import numpy as np
from common import PRODUCTS,EXPAND,save,paired,parent_file,read_jsonl,sha
from evidence.verify import groups,mask_cells
from scorecard import parents,read,table
from support.area import score
from support.score import bootstrap,compare,changes
from windows.early_score import aggregate
from vision.analyze import reduce


def sensitivity(scores,base,g):
    pos,neg,tiny=g["pos"],g["neg"],g["tiny"]
    cut=base[:16].max()
    own=base>cut
    alert=scores>cut
    dev=np.r_[pos,neg]
    d=scores[dev]-base[dev]
    sign=lambda z:np.sign(z[pos,None]-z[neg])
    return dict(n_dev=len(dev),mean_abs=float(abs(d).mean()),max_abs=float(abs(d).max()),
                median_abs=float(np.median(abs(d))),shift=float(d.mean()),
                same=int(np.sum(d==0)),pairs=len(pos)*len(neg),reversal=int(np.sum(sign(scores)*sign(base)<0)),
                ties=int(np.sum((sign(scores)==0)!=(sign(base)==0))),
                alert_changes=int(np.sum(alert[dev]!=own[dev])),frozen_cut=float(cut),
                frozen_tp=int(alert[pos].sum()),frozen_fp=int(alert[neg].sum()),
                frozen_micro=int(alert[pos[tiny[pos]]].sum()))


def main():
    methods={}
    refs={}
    outputs=[]; differences=[]; samples={}
    for run in parents():
        c=read(run,"protocol.json")
        p=c["product"]
        assert p not in methods
        methods[p]=run
        rows,h,g,ref=groups(p)
        expected=rows+h
        assert c["ids"]==[r["id"] for r in expected] and c["references"]==[r["id"] for r in ref]
        if "foreign" in c:
            _,_,_,other=groups(c["foreign"])
            assert c["foreign"]!=p and c["foreign_refs"]==[r["id"] for r in other]
        pred=read_jsonl(parent_file(run,"predictions.jsonl"))
        paired(pred,expected)
        vec=np.load(parent_file(run,"maps.npy"),allow_pickle=False)
        assert all(sha(x.tobytes())==r["sha"] for x,r in zip(vec,pred,strict=True))
        names=c["channels"]
        assert vec.shape==(len(expected),len(names),576) and np.isfinite(vec).all()
        previous=read(c["match"],p+".json")
        assert c["ids"]==previous["ids"]
        base=np.asarray(previous["values"]["delta.23.mix"])
        count=mask_cells([rows[i] for i in g["pos"]],24)
        samples[p]={}; values={}
        for k,x in zip(names,vec.transpose(1,0,2),strict=True):
            z=reduce(x,6)
            if k=="own":
                assert np.allclose(z,base,atol=1e-10,rtol=0)
            r,v=score(p,672,rows,g,count,x,k,6)
            samples[p][k]=v
            outputs.append(r)
            means=np.array([item["error"][k]["mean"] for item in pred])
            peaks=np.array([item["error"][k]["peak"] for item in pred])
            dev=np.r_[g["pos"],g["neg"]]
            differences.append(dict(product=p,arm=k,map_mean=float(means[dev].mean()),map_peak=float(peaks[dev].max()),
                                    **sensitivity(z,base,g)))
            values[k]=z.tolist()
        save(p+".json",dict(ids=c["ids"],values=values))
        refs[p]=c["match"]
    assert set(methods)==set(PRODUCTS+EXPAND)
    table("products.csv",outputs)
    table("checks.csv",differences)
    total=aggregate(outputs,names)
    table("all.csv",total)
    controls={p:{k:compare(d[k],d["own"]) for k in names} for p,d in samples.items()}
    ci=bootstrap(controls,names)
    contrasts=[]
    for k in names:
        selected=[d for d in differences if d["arm"]==k]
        diff={m:np.concatenate([v[k][m] for v in controls.values()]) for m in controls[PRODUCTS[0]][k]}
        summary={}
        for j in ("pairs","reversal","ties","alert_changes","frozen_fp","frozen_tp","frozen_micro"):
            summary[j]=sum(d[j] for d in selected)
        for j in ("mean_abs","map_mean"):
            summary[j]=sum(d[j]*d["n_dev"] for d in selected)/506
        for j in ("max_abs","map_peak"):
            summary[j]=max(d[j] for d in selected)
        contrasts.append(dict(arm=k,**summary,**changes(diff),**ci[k]))
    table("paired.csv",contrasts)
    save("summary.json",dict(index=methods,ref=refs,rows=total))


if __name__=="__main__":
    main()
