"""M04. Carry the H02b fixed-cost allocation to a stronger early readout.

The cross-tower arms use two frozen visual towers. The within-tower, same
input arms can share a prefix. No timing is inferred from these predictions.
"""
import numpy as np
from common import expired, save
from contrast.score import load, P, NAMES
from evidence.permutation import ranks, shuffle, evaluate as shuffled_scores, combine
from evidence.policy import standard
from evidence.utility import evaluate, aggregate
from scorecard import dump_metrics, metric, parents, read, table
from vision.analyze import reduce
from types import SimpleNamespace


def plans():
    # Cross-scale paired decomposition, then within-scale early exit.
    for first in ["3B","7B"]:
        for last in ["3B","7B"]:
            yield f"{first}.392.b20", f"{last}.672.b23"
        yield f"{first}.392.b20",f"{first}.672.b20"
        for a,b in [(12,20),(16,23)]:
            yield f"{first}.392.b{a}",f"{first}.392.b{b}"


def inputs(index,p):
    scores={}
    items=None
    for size in ("3B","7B"):
        for side in (392,672):
            run=index[p][str(side)][size]
            product,d,m,rows,h,g,x,_=load(run)
            assert (product,d,m)==(p,side,size)
            if items is not None:
                assert items==rows+h
            items=rows+h
            for name in ["b12","b16","b18","b20","b23","b24"]:
                v=x[:,NAMES.index(name)]
                scores[f"{size}.{side}.{name}"]=standard(reduce(v,2 if side==392 else 6))
    return SimpleNamespace(name=p,rows=rows,hidden=h,group=g,fit=slice(0,16),
                           dev=slice(16,len(rows)),hid=slice(len(rows),len(items))),scores


def summarize(q,arm):
    row=dict(arm=arm)
    for k in ["tiny","fp","tiny_roc05","all_roc05","concordance"]:
        v=q[k]
        row[k]=v[0]
        row[k+"_mean"]=v[1:].mean()
        row[k+"_lo"],row[k+"_hi"]=np.quantile(v[1:],[.025,.975])
        row[k+"_rank"]=np.mean((v[1:]<v[0])+.5*(v[1:]==v[0]))
    return row


def main():
    a,b=parents()[:2]
    index=read(a)["index"]
    data=[];null={};partial=[]
    for p in P:
        expired()
        d,all_z=inputs(index,p)
        old=read(b,p+".json")
        ids=[r["id"] for r in d.rows+d.hidden]
        assert ids==old["ids"]
        parts,rank=ranks(len(d.rows),len(ids),p)
        export={"ids":ids,"z":{k:v.tolist() for k,v in all_z.items()},"plans":{}}
        for first,last in plans():
            start,late=all_z[first],all_z[last]
            end=.5*(start+late)
            go=np.abs(start-max(start[:16]))<=1
            never=np.zeros(len(ids),dtype=bool)
            mix=np.where(go,end,start)
            label=first+"+"+last
            if (first,last)==("3B.392.b20","3B.672.b23"):
                assert np.array_equal(start,old["base"]["b20"]["first"])
                assert np.array_equal(end,old["base"]["b20"]["end"])
                assert np.array_equal(mix,old["scores"]["b20/band"])
                assert np.flatnonzero(go).tolist()==old["calls"]["b20/band"]
            export["plans"][label]=dict(actions=np.flatnonzero(go).tolist())
            obs={}
            for policy,z,act in [("stop",start,never),("late",late,~never),("always",end,~never),("band",mix,go)]:
                val=evaluate(d,z,act,start,label+"/"+policy)
                obs[policy]=val
                data.append(val)
            q=shuffled_scores(start,end,shuffle(parts,rank,go),d.group)
            null.setdefault(label,[]).append(q)
            s=summarize(q,label)
            partial.append(dict(product=p,**s,stop=obs["stop"]["macro_tiny"],late=obs["late"]["macro_tiny"],
                                always=obs["always"]["macro_tiny"],calls=obs["band"]["calls"]))
        save(p+".json",export)
    total=aggregate(data)
    perm=[];metrics=[]
    by_arm={r["arm"]:r for r in total}
    for label,vals in null.items():
        q=combine(vals)
        res=summarize(q,label)
        for key in ("late","stop","always","band"):
            t=by_arm[label+"/"+key]
            for v in ("macro_tiny","macro_all","auc_all","micro","fp","win","calls"):
                res[key+"_"+v]=t[v]
        rows=[v for v in partial if v["arm"]==label]
        delta=np.array([r["tiny_roc05"]-r["stop"] for r in rows])
        diff=np.array([r["tiny_roc05"]-r["tiny_roc05_mean"] for r in rows])
        assert len(rows)==6 and abs(res["tiny_roc05"]-res["band_macro_tiny"])<1e-12
        res.update(min_drop_one_vs_stop=min((delta.sum()-delta)/5),positive_vs_stop=int((delta>0).sum()),
                   min_drop_one_vs_shuffle=min((diff.sum()-diff)/5),positive_vs_shuffle=int((diff>0).sum()))
        perm.append(res)
        metrics.append(metric("M04","six-dev",label,"roc05_tiny_band",res["tiny_roc05"],"fraction","comparison.csv"))
        print(label, *(round(res[k],4) for k in "band_calls band_micro band_fp stop_macro_tiny late_macro_tiny always_macro_tiny band_macro_tiny tiny_roc05_mean tiny_roc05_hi min_drop_one_vs_stop".split()))
    table("comparison.csv",perm)
    table("product-permutation.csv",partial)
    table("macro.csv",total)
    table("products.csv",data)
    dump_metrics(metrics)
    save("summary.json",dict(sources=[a,b],regression="all 774 H02a b20-band actions and scores exact",
                             n=506,dev_products=P,window="within 1 of max of 16 trainfit z, then average first+late",
                             k="2 at 392 or 6 at 672",plans=list(plans()),
                             budget="late column indicates late model standalone, not an extra call",
                             uncertainty="Conditional permutations. Leave-one-development-product-out sensitivity.",
                             timing="not measured"))


if __name__=="__main__":
    main()
