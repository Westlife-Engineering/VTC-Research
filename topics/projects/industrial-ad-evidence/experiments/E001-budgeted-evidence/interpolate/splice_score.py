"""I03. Two-by-two prefix/suffix exchange and shared-prefix map averages."""
from itertools import product
import numpy as np
from common import expired,save,paired,read_jsonl,parent_file,sha
from contrast.score import P,NAMES,load
from evidence.verify import mask_cells,groups
from scale.audit import record,macro,effect,pooled
from scorecard import parents,read,table,metric,dump_metrics

TAPS=(18,20,23)
POINTS=(8,16)
MODELS=("3B","7B")
METHODS=("33","37","73","77","3both","7both","both3","both7","both")
COMPARISONS=(("33","37"),("77","73"),("33","73"),("77","37"),("33","3both"),
             ("77","7both"),("both","3both"),("both","7both"),("33","both"),("77","both"))


def inputs(run,side):
    cfg=read(run,"design.json")
    p=cfg["product"]
    assert cfg["models"]==list(MODELS) and cfg["taps"]==list(TAPS) and cfg["points"]==list(POINTS)
    rows,h,g,refs=groups(p)
    assert [r["id"] for r in refs]==cfg["references"]
    rec=read_jsonl(parent_file(run,"predictions.jsonl"))
    paired(rec,rows+h)
    with np.load(parent_file(run,f"splice{side}.npz"),allow_pickle=False) as f:
        maps,ratio=f["maps"],f["ratio"]
    assert maps.shape==(len(rec),16,(side//28)**2) and ratio.shape==(len(rec),16,4*(side//28)**2)
    assert np.isfinite(maps).all() and np.isfinite(ratio).all()
    assert all(sha(y.tobytes()+z.tobytes())==r["sha"][str(side)] for y,z,r in zip(maps,ratio,rec,strict=True))
    axes=cfg["axes"]
    ctrl=[]
    for i,key in enumerate(MODELS):
        data=load(cfg["endpoints"][str(side)][key])
        assert data[:5]==(p,side,key,rows,h)
        ctrl.append(data)
        for point in POINTS:
            a=axes.index(f"base.{i}.{point}")
            assert np.array_equal(maps[:,a],data[6][:,NAMES.index("b"+str(point))])
    for point,depth in product(POINTS,TAPS):
        z={};hot={}
        for i,m in enumerate(("3","7")):
            idx=NAMES.index("b"+str(depth))
            z[m+m]=ctrl[i][6][:,idx]
            vals=ctrl[i][7][:,idx]
            k=(vals.shape[-1]-1)//2
            hot[m+m]=vals>10*np.partition(vals,k,axis=1)[:,k,None]
            key=m+str(10-int(m))
            idx=axes.index(f"change.{i}.{point}.{depth}")
            z[key]=maps[:,idx]
            hot[key]=ratio[:,idx]>10
        for out,a,b in [("3both","33","37"),("7both","77","73"),("both3","33","73"),("both7","77","37"),("both","33","77")]:
            z[out]=.5*(z[a].astype(float)+z[b])
        yield p,rows,h,g,point,depth,z,hot


def factorial(d):
    cols=("m14","tiny_roc05","auc_all","tiny_pixel","m14_hit","high_ratio")
    for col in cols:
        a,b,c,e=(d[k][col] for k in ("33","37","73","77"))
        early=.5*(c-a+e-b)
        late=.5*(b-a+e-c)
        assert abs(early+late-(e-a))<1.e-10
        yield col,dict(total=e-a,prefix=early,suffix=late,interaction=e-c-b+a,
                       pref_given3=c-a,pref_given7=e-b,suff_given3=b-a,suff_given7=e-c)


def main():
    index={read(t)["product"]:t for t in parents()[:6]}
    assert set(index)==set(P)
    detail=[];paired_rows=[];parts=[]
    for p,side in product(P,(392,672)):
        expired()
        k=2 if side==392 else 6
        for name,rows,h,g,point,depth,z,hot in inputs(index[p],side):
            assert p==name
            counts=mask_cells([rows[i] for i in g["pos"]],side//28)
            data={}
            for label in METHODS:
                key=f"{side}.s{point}.b{depth}.{label}"
                cost=depth if label in ("33","37","73","77") else 2*depth-point if label in ("3both","7both") else 2*depth
                d,v=record(p,side,rows,g,counts,z[label],key,k,seam=point,depth=depth,method=label,blocks=cost)
                if label in hot:
                    a=hot[label][16:len(rows)]
                    d["high_ratio"]=a.mean()
                    for j,end in enumerate(("33","77")):
                        b=hot[end][16:len(rows)]
                        d["high_both_"+str(j)]=(a&b).mean()
                        d["unchanged_map_"+str(j)]=int((z[label][16:len(rows)]==z[end][16:len(rows)]).all(1).sum())
                detail.append(d)
                data[label]=d,v
            for a,b in COMPARISONS:
                paired_rows.append(dict(product=p,side=side,seam=point,depth=depth,left=a,right=b,**effect(data[a],data[b])))
            for field,row in factorial({k:v[0] for k,v in data.items()}):
                parts.append(dict(product=p,side=side,seam=point,depth=depth,metric=field,**row))
    report=[];effects=[];totals=[];metrics=[]
    for side,point,depth in product((392,672),POINTS,TAPS):
        def group(data):
            return [r for r in data if (r["side"],r["seam"],r["depth"])==(side,point,depth)]
        for label in METHODS:
            q=[r for r in group(detail) if r["method"]==label]
            d=macro(q,"arm side k seam depth method blocks".split())
            if "high_ratio" in q[0]:
                for k in ("high_ratio","high_both_0","high_both_1"):
                    d[k]=np.mean([r[k] for r in q])
                for k in ("unchanged_map_0","unchanged_map_1"):
                    d[k]=sum(r[k] for r in q)
            report.append(d)
            if depth in (20,23):
                metrics.append(metric("I03","six-dev",d["arm"],"m14_tiny",d["m14"],"fraction","macro.csv"))
        for a,b in COMPARISONS:
            q=[r for r in group(paired_rows) if (r["left"],r["right"])==(a,b)]
            effects.append(pooled(q,"side seam depth left right".split()))
        for field in dict.fromkeys(r["metric"] for r in parts):
            q=[r for r in group(parts) if r["metric"]==field]
            assert [r["product"] for r in q]==list(P)
            d=dict(side=side,seam=point,depth=depth,metric=field)
            for k in "total prefix suffix interaction pref_given3 pref_given7 suff_given3 suff_given7".split():
                v=np.array([r[k] for r in q])
                d[k]=v.mean()
                if k in ("prefix","suffix","interaction"):
                    loo=(v.sum()-v)/5
                    d[k+"_min"]=loo.min()
                    d[k+"_max"]=loo.max()
            totals.append(d)
            if field=="m14":
                print(side,point,depth,*(round(r["m14"],3) for r in report[-len(METHODS):]),
                      "interaction",round(d["interaction"],3))
    table("macro.csv",report)
    table("product.csv",detail)
    table("effects.csv",effects)
    table("paired.csv",paired_rows)
    table("factorial.csv",totals)
    table("parts.csv",parts)
    dump_metrics(metrics)
    save("summary.json",dict(index=index,products=P,methods=METHODS,depths=TAPS,seams=POINTS,n=506,auxiliary=172,
        controls="Both pivot maps for both towers rechecked against M02 at 392 and 672.",
        symbols="xy = tower x through seam, y after. xboth shares prefix x. bothy applies y to both distinct prefixes. both = original map mean.",
        cost="Counts block executions without attention, loading, synchronization or number of bank searches. Not latency.",
        attribution="Mean of both switch orders for prefix and suffix. Interaction 77-73-37+33."))


if __name__=="__main__":
    main()
