"""I07. Complete intervention table. Every path changes a single segment at each step."""
from itertools import combinations,product,permutations
import numpy as np
from common import expired,save
from contrast.score import P
from evidence.verify import mask_cells
from firstblocks.score import load,summary,levels,by_group
from firstblocks.fill import ORIGINAL,SENTINELS,UNIVERSE
from firstblocks.run import DEPTHS
from scorecard import parents,read,table,dump_metrics,metric

SEGMENTS="ELGR"
COUNTS=("micro","tp","fp","tiny_hit","tiny_hit_alert","win","near_win")
RATES=("m14","m1","m4","m14_hit","tiny_pixel","tiny_roc05","auc_all","vis_rate","dev_tail","h_norm","v_norm")
ORDERS=tuple(map("".join,permutations(SEGMENTS)))


def corners(factors):
    free=[s for s in SEGMENTS if s not in factors]
    for context in product("37",repeat=len(free)):
        keys=[]
        for changes in product("37",repeat=len(factors)):
            vals=dict(zip(free+list(factors),context+changes,strict=True))
            keys.append("".join(vals[k] for k in SEGMENTS))
        yield "".join(context),keys


def delta(values,keys):
    if len(keys)==2:
        return values[keys[1]]-values[keys[0]]
    a,b,c,d=keys
    return values[d]-values[c]-values[b]+values[a]


def assign(metrics,deletes):
    for col in COUNTS+RATES:
        values={k:v[col] for k,v in metrics.items()}
        for seg in [*SEGMENTS,*map("".join,combinations(SEGMENTS,2))]:
            for context,keys in corners(seg):
                yield dict(metric=col,segments=seg,background=context,value=delta(values,keys))
        assigned=[]
        for seg in SEGMENTS:
            contributions=[];sensitivity=[]
            for order in ORDERS:
                done=order[:order.index(seg)]
                keys=["".join("7" if k in done+switch else "3" for k in SEGMENTS)
                      for switch in ("",seg)]
                contributions.append(delta(values,keys))
                if col=="m14":
                    sensitivity.append(delta(deletes,keys))
            v=np.mean(contributions)
            assigned.append(v)
            row=dict(metric=col,segments=seg,background="shapley",value=v)
            if col=="m14":
                delete=np.mean(sensitivity,axis=0)
                assert abs(v-delete.mean())<1e-12
                row.update(delete_min=delete.min(),delete_max=delete.max())
            yield row
        assert abs(sum(assigned)-(values["7777"]-values["3333"]))<1e-10


def aggregate(parts):
    for rec,q in by_group(parts,["depth","metric","segments","background"]):
        v=np.array([s["value"] for s in q])
        count=rec["metric"] in COUNTS
        left=(v.sum()-v)/(1 if count else 5)
        rec.update(value=v.sum() if count else v.mean(),positive=int((v>1e-12).sum()),
                   negative=int((v< -1e-12).sum()),drop_lo=left.min(),drop_hi=left.max())
        if "delete_min" in q[0]:
            rec.update(delete_lo=np.mean([s["delete_min"] for s in q]),delete_hi=np.mean([s["delete_max"] for s in q]))
        yield rec


def contrasts(macro):
    """Walsh decomposition of the quality table, all sixteen vertices equally likely."""
    for depth in DEPTHS:
        for field in COUNTS+RATES:
            levels={s["arm_name"]:s[field] for s in macro if s["depth"]==depth}
            assert set(levels)==set(UNIVERSE)
            y=np.asarray([levels[k] for k in UNIVERSE])
            y=y-y.mean()
            total=np.mean(y*y)
            reconstruction=np.zeros_like(y)
            for count in range(1,5):
                for terms in combinations(range(4),count):
                    basis=np.array([np.prod([1 if k[i]=="7" else -1 for i in terms]) for k in UNIVERSE])
                    b=np.mean(basis*y)
                    reconstruction+=b*basis
                    yield dict(depth=depth,metric=field,segments="".join(SEGMENTS[j] for j in terms),
                               coefficient=b,share=b*b/total if total>1.e-16 else None)
            assert np.max(np.abs(reconstruction-y))<1.e-10


def main():
    i05,*runs=parents()
    baseline=read(i05)["index"]
    idx={p:r for r in runs for p in read(r)["products"]}
    assert set(idx)==set(P)
    detail=[];parts=[]
    for p in P:
        expired()
        run=idx[p]
        assert read(run)["link"]==i05 and read(run)["first"]==baseline[p]
        a,b,_,base=load(baseline[p],p)
        rows,h,g,new=load(run,p)
        assert (a,b)==(rows,h)
        counts=mask_cells([rows[i] for i in g["pos"]],14)
        for d in DEPTHS:
            x={key:base[d][source] for key,source in ORIGINAL.items()}
            assert all(np.array_equal(x[k],new[d][k]) for k in SENTINELS)
            x.update(new[d])
            assert set(x)==set(UNIVERSE)
            metrics={};deletes={}
            for k in UNIVERSE:
                metrics[k],deletes[k]=summary(p,rows,g,counts,x[k],d,k)
                detail.append(metrics[k])
            parts.extend(dict(product=p,depth=d,**v) for v in assign(metrics,deletes))
    macro=levels(detail)
    all_effects=list(aggregate(parts))
    values=list(contrasts(macro))
    shapley=[v for v in all_effects if v["background"]=="shapley"]
    for seg in SEGMENTS:
        for d in DEPTHS:
            row=next(v for v in shapley if (v["depth"],v["metric"],v["segments"])==(d,"m14",seg))
            contexts=[v["value"] for v in all_effects if v["depth"]==d and v["metric"]=="m14"
                      and v["segments"]==seg and v["background"]!="shapley"]
            print(d,seg,*(round(row[k],4) for k in ("value","drop_lo","drop_hi","delete_lo","delete_hi")),
                  "all contexts",round(min(contexts),4),round(max(contexts),4))
    table("i07-products.csv",detail)
    table("i07-levels.csv",macro)
    table("i07-parts.csv",parts)
    table("i07-effects.csv",all_effects)
    table("i07-attribution.csv",shapley)
    table("i07-walsh.csv",values)
    dump_metrics([metric("I07","six-dev",v["segments"],"m14_shapley",v["value"],"fraction","i07-attribution.csv")
                  for v in shapley if v["depth"]==20 and v["metric"]=="m14"])
    save("summary.json",dict(index=idx,prior=i05,segments=SEGMENTS,orders=ORDERS,universe=UNIVERSE,
                             background="values in E,L,G,R order of nonvaried segments, or shapley across all 24 orders",
                             counters=COUNTS,averages=RATES,n=506,auxiliary=172))


if __name__=="__main__":
    main()
