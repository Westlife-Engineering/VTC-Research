"""L03. Validate physical computation against L02 and compute paired object diagnostics."""
import numpy as np
from common import EXPAND,PRODUCTS,save,paired,parent_file,read_jsonl,sha
from evidence.verify import groups,mask_cells
from scorecard import parents,read,table
from support.area import score
from support.score import bootstrap,changes,compare
from vision.analyze import reduce


def main():
    sim,*runs=parents()
    outputs=[]
    effects={}
    check=[]
    index={}
    for run in runs:
        h=read(run,"protocol.json")
        p=h["product"]
        assert h["sim"]==sim and p not in index
        index[p]=run
        rows,hidden,g,refs=groups(p)
        order=rows+hidden
        assert h["references"]==[r["id"] for r in refs] and h["ids"]==[r["id"] for r in order]
        old=read(sim,p+".json")
        assert h["ids"]==old["ids"]
        pred=read_jsonl(parent_file(run,"predictions.jsonl"))
        paired(pred,order)
        data=np.load(parent_file(run,"maps.npy"),allow_pickle=False)
        assert all(sha(v.tobytes())==r["sha"] for v,r in zip(data,pred,strict=True))
        names=h["channels"]
        assert data.shape==(len(order),len(names),576) and np.isfinite(data).all()
        counts=mask_cells([rows[i] for i in g["pos"]],24)
        values={}; sample={}
        for key,x in zip(names,data.transpose(1,0,2),strict=True):
            raw=reduce(x,6)
            values[key]=raw.tolist()
            s,v=score(p,672,rows,g,counts,x,key,6)
            outputs.append(s)
            sample[key]=v
            oldv=np.array(old["values"][key+"@672.k6"])
            pos=g["pos"]; neg=g["neg"]
            dev=np.r_[pos,neg]
            alert=raw>raw[:16].max()
            oldalert=oldv>oldv[:16].max()
            sign=lambda z:np.sign(z[pos,None]-z[neg])
            check.append(dict(product=p,arm=key,n=len(order),max_abs=float(abs(raw-oldv).max()),
                              same=int(np.sum(raw==oldv)),flip=int(np.sum(alert[dev]!=oldalert[dev])),
                              inverted=int(np.sum(sign(raw)*sign(oldv)<0)),
                              ties_changed=int(np.sum((sign(raw)==0)!=(sign(oldv)==0)))))
        effects[p]={a:{b:compare(sample[a],sample[b]) for b in names} for a in names}
        save(p+".json",dict(ids=h["ids"],values=values))
    assert set(index)==set(PRODUCTS+EXPAND)
    table("products.csv",outputs)
    table("checks.csv",check)
    total=[]
    for key in names:
        rows=[r for r in outputs if r["arm"]==key]
        d=dict(arm=key)
        for k in "n_tiny n_pos n_neg n near_n micro tp fp win tie near_win near_tie tiny_hit tiny_hit_alert null".split():
            d[k]=sum(r[k] for r in rows)
        for k in "auc_all tiny_roc05 tiny_pixel".split():
            d[k]=float(np.mean([r[k] for r in rows]))
        total.append(d)
        print(key,*[round(d[t],4) for t in ("auc_all","micro","fp","tiny_roc05","win","near_win","tiny_hit")])
    table("all.csv",total)
    report=[]
    for a in ["heat.9.23.mix","heat.4.23.mix"]:
        by_product={p:effects[p][a] for p in effects}
        ci=bootstrap(by_product,names)
        for b in names:
            merged={k:np.concatenate([z[b][k] for z in by_product.values()]) for k in by_product[PRODUCTS[0]][b]}
            report.append(dict(arm=a,vs=b,**changes(merged),**ci[b]))
    table("paired.csv",report)
    save("summary.json",dict(index=index,sim=sim,rows=total,paired="5000 within-product object resamples, fitted thresholds held fixed"))


if __name__=="__main__":
    main()
