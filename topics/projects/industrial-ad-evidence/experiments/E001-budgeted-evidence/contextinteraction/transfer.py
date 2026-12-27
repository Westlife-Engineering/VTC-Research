"""PD02. Cross-model, answer-blind half-budget choices scored against actual deletions."""
import numpy as np
from scipy.stats import rankdata
from common import expired, save
from contextinteraction.effects import weights
from contextinteraction.records import mr,nz
from multitask.grade import bootstrap
from responsefield.estimate import cosine
from scorecard import parents, table, metric, dump_metrics


def residual(x,labels):
    y = np.asarray(x,dtype=float).copy()
    for label in set(labels):
        ix = np.array([k==label for k in labels])
        y[ix]-=x[ix].mean()
    return y


def correlations(u,v,task,image):
    def corr(x,y):
        return cosine(x-x.mean(),y-y.mean())
    return dict(raw=corr(u,v),rank=corr(rankdata(u),rankdata(v)),
                by_task=cosine(residual(u,task),residual(v,task)),
                by_image=cosine(residual(u,image),residual(v,image)))


def evaluate(src,tgt,group,teacher,totals,policies,aligned):
    expired()
    assert src.keys()==tgt.keys()
    keys = sorted(src)
    pairs = [(src[k],tgt[k]) for k in keys]
    assert all(s["identity"]==t["identity"] for s,t in pairs)
    if group.startswith("mr"):
        assert all(np.array_equal(s["selected"],t["selected"]) for s,t in pairs)
    task = [s["identity"][3] for s,t in pairs]
    strata = [(s["identity"][2],s["identity"][3]) for s,t in pairs]
    images = [k[0] for k in keys]
    img,ii = np.unique(images,return_inverse=True)
    ii = ii.reshape(-1)
    source = {i:z[0] for i,z in zip(images,strata)}
    idx = bootstrap([source[i] for i in img])
    meta = dict(panel=group,teacher=teacher,n=len(keys),images=len(img))
    x = {k:np.array([s["features"][k] for s,t in pairs]) for k in pairs[0][0]["features"]}
    y = {k:np.array([t["y"][k] for s,t in pairs]) for k in pairs[0][1]["y"]}
    y["benefit"] = y["loss"]-y["gain"]
    totals.append(dict(**meta,**{k:v.sum() for k,v in y.items()}))
    for name in pairs[0][0]["vectors"]:
        u,v = x[name],np.array([t["features"][name] for s,t in pairs])
        vs = [cosine(s["vectors"][name],t["vectors"][name]) for s,t in pairs]
        aligned.append(dict(**meta,field=name,**correlations(u,v,task,images),direction=np.mean(vs)))
    # Secondary: subtract the image mean or rank by other questions only.
    e = x["even"]
    counts = np.bincount(ii)[ii]
    assert counts.min()>1
    x["within"] = residual(e,images)
    x["others"] = (np.bincount(ii,e)[ii]-e)/(counts-1)
    for k,u in x.items():
        w = weights(u,strata)
        assert abs(w.sum()-len(keys)/2)<1e-9
        record = dict(**meta,signal=k,kept=w.sum())
        for stat in ("changed","loss","gain","benefit"):
            a = y[stat]
            record[stat] = w@a
            record[stat+"_excess"] = (w-.5)@a
            if stat in ("changed","benefit"):
                # Conditional on the permutation strata and the fixed assignment.
                v = np.bincount(ii,(w-.5)*a)
                lo,hi = np.percentile(v[idx].sum(1),[2.5,97.5])
                record[stat+"_lo"],record[stat+"_hi"] = lo,hi
        record["expected"] = y["short"].sum()+record["benefit"]
        policies.append(record)


def main():
    ids = parents()
    m = dict(mr(k) for k in ids[:2])
    z = dict(nz(k) for k in ids[2:4])
    assert set(z)==set(m)=={"3B","7B"}
    totals,policies,aligned = [],[],[]
    for a,b in (("3B","7B"),("7B","3B")):
        def add(s,t,name):
            evaluate(s,t,name,a,totals,policies,aligned)
        add(m[a]["own"],m[b]["transfer"],"mr")
        add(m[a]["random"],m[b]["random"],"mr_random")
        overlap = set(m[a]["own"])
        assert overlap < set(z[a])==set(z[b]) and len({k[0] for k in overlap})==16
        add(z[a],z[b],"nz")
        for known,name in ((True,"nz_mr"),(False,"nz_rest")):
            def keep(data):
                return {k:r for k,r in data.items() if (k in overlap)==known}
            add(keep(z[a]),keep(z[b]),name)
    table("totals.csv",totals)
    table("policy.csv",policies)
    table("align.csv",aligned)
    dump_metrics([metric("PD02 "+r["panel"],"mmad",r["teacher"],"net over half","%.6f"%r["benefit_excess"],
                         "expected count","policy.csv") for r in policies if r["signal"]=="even"])
    save("summary.json",dict(inputs=ids,n=144,questions=712,seed=2481,bootstrap=4096,
                             split="MMAD development. MR subset of NZ."))


if __name__=="__main__":
    main()
