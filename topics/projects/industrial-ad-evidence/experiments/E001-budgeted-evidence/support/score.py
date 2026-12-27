"""Score J01/02. GT is only opened here, after all arm predictions are on disk."""
import json
import numpy as np
from common import OUT, EXPAND, PRODUCTS, expired, paired, parent_file, read_jsonl, save, sha
from evidence.verify import groups, mask_cells, localization, audit_maps, totals
from scorecard import parents, read, table
from vision.analyze import reduce


def load(run):
    c=read(run,"protocol.json")
    p,side,names=c["product"],c["side"],c["channels"]
    rows,h,g,refs=groups(p)
    order=rows+h
    assert c["ids"]==[r["id"] for r in order] and c["references"]==[r["id"] for r in refs]
    pred=read_jsonl(parent_file(run,"predictions.jsonl"))
    paired(pred,order)
    x=np.load(parent_file(run,"maps.npy"),allow_pickle=False)
    assert x.shape==(len(order),len(names),(side//28)**2) and np.isfinite(x).all()
    assert all(sha(v.tobytes())==r["sha"] for r,v in zip(pred,x,strict=True))
    source=c["parent"]
    old=read(source,"protocol.json")
    assert all(old[k]==c[k] for k in ("product","side","references","ids"))
    base=np.load(parent_file(source,"maps.npy"),allow_pickle=False)
    n=g["nfit"]
    checks=[]
    for key,oldname in [("independent","20.raw.eight"),("both_mean","20.cell.eight")]:
        a,b=x[:,names.index(key)],base[:,old["channels"].index(oldname)]
        u,v=reduce(a,2),reduce(b,2)
        dev=slice(n,len(rows))
        checks.append(dict(product=p,side=side,parent=source,arm=key,n=len(a),
                        max_abs=float(abs(a-b).max()),changed=int((a!=b).any(1).sum()),
                        alerts=int(np.sum((u[dev]>u[:n].max())!=(v[dev]>v[:n].max())))))
    return p,side,rows,h,g,names,x,checks


def paired_vectors(x,rows,g,counts):
    # Stratify matched pairs and actual development pieces separately by product.
    m=len(rows)
    score=reduce(x,2)
    assert len(score)==m+len(g["ix"])
    pos,neg=g["pos"],g["neg"]
    alert=score>score[:g["nfit"]].max()
    gap=score[g["ix"]]-score[m:]
    win=(gap>0).astype(float)+.5*(gap==0)
    tiny=g["tiny"][pos]
    hit=localization(x[pos],counts)["hit"][tiny]
    return dict(win=win,near=win[g["close"]],hit=hit,fp=alert[neg],tp=alert[pos],micro=alert[pos[tiny]],
                both=hit&alert[pos[tiny]])


def compare(v,base):
    return {k:np.asarray(vals,float)-base[k] for k,vals in v.items()}


def changes(d):
    r={}
    for k,v in d.items():
        r[k+"_up"]=int(np.sum(v>0))
        r[k+"_down"]=int(np.sum(v<0))
        r[k+"_diff"]=float(v.sum())
    return r


def bootstrap(by_product,names):
    # Each product has a fixed weight equal to its original number of cases.
    # Paired within product. No new fit sample or refits in the interval.
    rng=np.random.default_rng(3917)
    result={a:{} for a in names}
    for field in by_product[PRODUCTS[0]][names[0]]:
        draws=np.zeros((5000,len(names)))
        for p in PRODUCTS+EXPAND:
            mat=np.stack([by_product[p][a][field] for a in names],axis=1)
            if len(mat):
                sel=rng.integers(0,len(mat),size=(len(draws),len(mat)))
                draws+=mat[sel].sum(1)
        for a,(lo,hi) in zip(names,np.quantile(draws,[.025,.975],axis=0).T,strict=True):
            result[a][field+"_lo"]=float(lo)
            result[a][field+"_hi"]=float(hi)
    return result


def main():
    rows_out=[]
    effects={}
    checks=[]
    index={}
    contrast=[]
    for run in parents():
        expired()
        p,side,rows,h,g,names,x,ctrl=load(run)
        assert p not in index
        checks.extend(ctrl)
        index[p]=run
        counts=mask_cells([rows[i] for i in g["pos"]],side//28)
        base=paired_vectors(x[:,names.index("independent")],rows,g,counts)
        effects[p]={}
        for j,key in enumerate(names):
            z=x[:,j]
            scores=audit_maps(z,rows,g,side,counts=counts)
            effect=compare(paired_vectors(z,rows,g,counts),base)
            effects[p][key]=effect
            rows_out.append(dict(product=p,arm=key,side=side,**scores,**changes(effect)))
    assert set(index)==set(PRODUCTS+EXPAND)
    table("products.csv",rows_out)
    table("checks.csv",checks)
    allrows=totals(rows_out)
    table("all.csv",allrows)
    intervals=bootstrap(effects,names)
    for group,prods in [("all",PRODUCTS+EXPAND),("initial",PRODUCTS),("expand",EXPAND)]:
        for key in names:
            rows=[d for d in rows_out if d["product"] in prods and d["arm"]==key]
            totals_k="n_pos n_neg n_tiny micro tp fp n win tie near_n near_win near_tie tiny_hit tiny_alert_hit"
            totals_k={k:sum(r[k] for r in rows) for k in totals_k.split()}
            delta={k:np.concatenate([effects[p][key][k] for p in prods]) for k in base}
            means={k:np.mean([r[k] for r in rows]) for k in ("auc_all","tiny_roc05","tiny_pixel")}
            contrast.append(dict(scope=group,arm=key,**totals_k,**means,**changes(delta),
                                 **(intervals[key] if group=="all" else {})))
            if group=="all":
                row=contrast[-1]
                print(key,*[round(row[k],4) for k in "auc_all micro tp fp win near_win tiny_hit tiny_alert_hit tiny_roc05".split()])
    if "near_joint" in names:
        aligned={}
        for p in PRODUCTS+EXPAND:
            paired_effect={}
            for mode in ("free","ref","move","joint"):
                for alt,base_arm in (("near","even"),("dense","near")):
                    d=effects[p][alt+"_"+mode]
                    ref=effects[p][base_arm+"_"+mode]
                    paired_effect[alt+"_vs_"+base_arm+"_"+mode]=compare(d,ref)
            aligned[p]=paired_effect
        keys=list(aligned[PRODUCTS[0]])
        bounds=bootstrap(aligned,keys)
        pairs=[]
        for k in keys:
            v={field:np.concatenate([aligned[p][k][field] for p in PRODUCTS+EXPAND]) for field in base}
            pairs.append(dict(contrast=k,**changes(v),**bounds[k]))
        table("shift.csv",pairs)
    table("contrasts.csv",contrast)
    save("summary.json",dict(index=index,side=side,reference="independent",checks=checks,
                             notes="5000 object/pair bootstrap draws within fixed product; fit threshold fixed; exploratory",
                             rows=contrast))


if __name__=="__main__":
    main()
