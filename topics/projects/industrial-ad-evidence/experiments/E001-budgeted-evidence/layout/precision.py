"""C05. Repeat ranking and strict-fit alarms after merging sub-micro-unit score gaps.

The reported native score remains the original fp32 log-softmax difference.
Rounding to 6 decimals is a sensitivity check, not a new estimator.
"""
import numpy as np
from common import PRODUCTS, EXPAND, metrics, paired, parent_file, product_rows, read_jsonl, save
from scorecard import dump_metrics, metric, parents, read, table


def bootstrap(z,y,n,seed=117):
    rng=np.random.default_rng(seed)
    # Resample positives and negatives within each product. Identical draws for all columns.
    pos=z[n:][y]; neg=z[n:][~y]
    matrix=(pos[:,None,:]>neg[None,:,:])+.5*(pos[:,None,:]==neg[None,:,:])
    left=rng.multinomial(len(pos),np.ones(len(pos))/len(pos),size=4096)/len(pos)
    right=rng.multinomial(len(neg),np.ones(len(neg))/len(neg),size=4096)/len(neg)
    auc=np.einsum("bp,pqc,bq->bc",left,matrix,right,optimize=True)
    return np.quantile(np.c_[auc,auc[:,1]-auc[:,0]],[.025,.975],axis=0)


def compare(p,arm,s,y,m,n,extra=None,source="b16"):
    t=np.round(s,6)
    scores=np.stack([s,t]+([] if extra is None else [extra]),1)
    boot=bootstrap(scores,y,n)
    result=dict(product=p,source=source,arm=arm,max_round_error=float(np.max(abs(s-t))))
    first=None
    for j,name in enumerate(["native","round6","head32"][:scores.shape[1]]):
        z=scores[:,j]
        d,flags=metrics(z[n:],y,m,z[:n],first)
        if first is None:
            first=flags
        d.update(unique=len(np.unique(z[n:])),auc_lo=boot[0,j],auc_hi=boot[1,j],
                 rank_ties=int((z[n:][y,None]==z[n:][~y]).sum()),flips=int((flags!=first).sum()))
        result.update({name+"_"+k:v for k,v in d.items()})
    result.update(change_lo=boot[0,-1],change_hi=boot[1,-1])
    return result


def main():
    c1,c4,c2,c4off,*templates=parents()
    probes={read(k)["product"]:k for k in templates}
    assert set(probes)==set(PRODUCTS)
    data=[]; offsets=[]; probe=[]; report=[]
    for p in PRODUCTS+EXPAND:
        c,offset=(c1,c2) if p in PRODUCTS else (c4,c4off)
        sd=product_rows(p,"manifest" if p in PRODUCTS else "extension",seed="C01/42")
        rows=[r for role in ("fit","dev") for r in sd[role][1:]+sd[role][:1]]
        n=len(sd["fit"])
        y=np.array([r["label"] for r in rows[n:]],bool)
        m=np.array([r["tiny"] for r in rows[n:]],bool)
        for src,summary in read(c)[p].items():
            v=read(c,f"scores-{p}-{src}.json")
            assert v["ids"]==[r["id"] for r in rows]
            s={k:np.asarray(z) for k,z in v["scores"].items()}
            for key in ("full","uniform72","uniform192","top72","top192","fixed72","fixed192","gate_k",
                        "gate_uniform","gate_top","donor_uniform","reverse_uniform","mean72","mean192"):
                d=compare(p,key,s[key],y,m,n,source=src)
                assert d["native_auc"]==summary["arms"][key]["auc"]
                data.append(d)
            for arm,entry in read(offset)[p][src].items():
                rec=dict(product=p,source=src,method=arm,high=entry["high"],n=len(y),
                         fit_delta=entry["fit_delta"],sd_delta=entry["sd_delta"],
                         pos_delta=entry["pos_avg"],neg_delta=entry["neg_avg"])
                for key in ("low","high","raw","shifted_only","centered","standardized","reverse_raw","reverse_shifted"):
                    stat=entry["metrics"][key]
                    rec.update({key+"_"+k:stat[k] for k in ("auc","fp","micro","tp")})
                    if "permutation" in stat:
                        for field in ("auc","fp","micro"):
                            rec[key+"_permutation_"+field]=stat["permutation"][field][0]
                offsets.append(rec)
                if arm=="uniform" and src=="b16":
                    for key in ("raw","centered","shifted_only"):
                        report.append(metric("C-length",p+"-dev",key,"AUROC",rec[key+"_auc"],"fraction","offset.csv"))
            if src=="b16" and p in probes:
                r=read_jsonl(parent_file(probes[p],"predictions.jsonl"))
                paired(r,rows)
                for key in r[0]["scores"]:
                    z=np.array([v["scores"][key] for v in r])
                    d=compare(p,key,z[:,0],y,m,n,z[:,1])
                    if key.startswith("r0@"):
                        assert np.array_equal(s["fixed"+key.split("@")[1]],z[:,0])
                    probe.append(d)
    table("precision.csv",data)
    table("offset.csv",offsets)
    table("templates.csv",probe)
    slim=[]
    for r in data+probe:
        if r["arm"].startswith("fixed") or r in probe:
            slim.append({k:v for k,v in r.items() if k in ("product","arm","source")
                or k.endswith(("_auc","_auc_lo","_auc_hi","_unique","_flips","_rank_ties"))})
    table("coordinates.csv",slim)
    dump_metrics(report)
    save("summary.json",dict(precision=len(data),templates=len(probe),offsets=len(offsets),resamples=4096,
                             cutoff="own fit for each transformed score",boot="paired within product, class stratified"))


if __name__=="__main__":
    main()
