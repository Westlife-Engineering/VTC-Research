"""X01. Paired label, localization, attention mass, and cache interventions."""
import csv
from itertools import product
import numpy as np
from common import expired,save,sha,parent_file
from contrast.score import P
from earlywin.width import load as kload
from evidence.verify import mask_cells
from scale.audit import record,effect,macro,pooled
from scorecard import parents,read,table,metric,dump_metrics
from vision.analyze import reduce
from xcontext.change import ARMS,TAPS,LAYERS


def load(run):
    cfg=read(run,"design.json")
    p,rows,h,g,refs,ctrl=kload(cfg["k21"])
    assert cfg["product"]==p and cfg["ids"]==[r["id"] for r in rows+h]
    assert cfg["arms"]==list(ARMS) and cfg["taps"]==list(TAPS)
    assert [r["id"] for r in refs]==cfg["refs"]
    a=np.load(parent_file(run,"maps.npy"),allow_pickle=False)
    b=np.load(parent_file(run,"mass.npy"),allow_pickle=False)
    checks=list(csv.DictReader(parent_file(run,"checks.csv").open()))
    assert a.shape==(len(rows+h),len(ARMS),len(TAPS),196)
    assert b.shape==(len(rows+h),len(ARMS),2,16)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    for i,(r,x,y,c) in enumerate(zip(rows+h,a,b,checks,strict=True)):
        assert r["id"]==c["id"] and c["sha"]==sha(x.tobytes()) and c["mass"]==sha(y.tobytes())
    assert np.all((a==-10000.)==(a[:,:1,:1]==-10000.)) and np.all(np.sum(a[:,0,0]>-1,axis=-1)==96)
    for j in ("zero_value","foreign_value","permute_value"):
        assert np.all(b[:,ARMS.index(j),0]==b[:,0,0])
    ix=ARMS.index("masked")
    assert np.all(b[:,ix]==0)
    for i,j in enumerate(TAPS):
        assert np.array_equal(a[:,0,i],ctrl["mean384",j])
    return p,rows,h,g,a,b,ctrl


def main():
    index={read(r)["product"]:r for r in parents()[:6]}
    assert len(index)==6
    q=[];pairs=[];metrics=[]
    for p in P:
        expired()
        name,rows,h,g,a,b,ctrl=load(index[p])
        assert p==name
        counts=mask_cells([rows[k] for k in g["pos"]],14)
        pos,neg=g["pos"],g["neg"]
        tiny=pos[g["tiny"][pos]];dev=np.arange(16,len(rows))
        out=dict(ids=[r["id"] for r in rows+h],scores={})
        for i,j in enumerate(TAPS):
            parts={};target=a[:,0,i]
            full=ctrl["full",j];selected=target>=-1
            base=reduce(target,2)
            for col,arm in enumerate(ARMS):
                key=f"{arm}.b{j}"
                mat=a[:,col,i]
                s=reduce(mat,2)
                out["scores"][key]=s.tolist()
                d,obs=record(p,392,rows,g,counts,mat,key,2,mode=arm,depth=j)
                d.update(changed=np.sum(s[dev]!=base[dev]),changed_fit=np.sum(s[:16]!=base[:16]),
                         err=np.mean(np.abs(s[dev]-base[dev])),err_max=np.max(np.abs(s-base)),
                         err_cells=np.max(np.abs(mat-target)),to_full=np.abs(mat[dev]-full[dev])[selected[dev]].mean(),
                         normal=np.mean(s[neg]),fit_peak=np.max(s[:16]),tiny=np.mean(s[tiny]))
                for l,layer in enumerate(LAYERS):
                    for k,ix in (("normal",neg),("tiny",tiny)):
                        d[f"mass{layer+1}_{k}"]=b[ix,col,l].mean() if layer+1<=j else None
                parts[arm]=d,obs;q.append(d)
            for ref in ("aligned","masked","foreign"):
                for arm in ARMS:
                    if ref==arm:
                        continue
                    pairs.append(dict(product=p,source=ref,mode=arm,depth=j,**effect(parts[ref],parts[arm])))
        save(p+".json",out)
    out=[];diffs=[]
    for j,arm in product(TAPS,ARMS):
        rows=[r for r in q if (r["depth"],r["mode"])==(j,arm)]
        d=macro(rows,["arm","mode","depth"])
        for k in "changed changed_fit err err_max err_cells to_full normal fit_peak tiny mass8_normal mass8_tiny mass16_normal mass16_tiny".split():
            v=[r[k] for r in rows]
            d[k]=(None if v[0] is None else sum(v) if k.startswith("changed") else
                  max(v) if k in ("err_max","err_cells") else np.mean(v))
        out.append(d)
        if j==23:
            print(arm,*(round(d[k],4) for k in "m14 tiny_roc05 auc_all micro fp win tiny_hit err_max to_full mass8_normal".split()))
        metrics.append(metric("X01","six-dev",d["arm"],"m14",d["m14"],"fraction","macro.csv"))
        for ref in ("aligned","masked","foreign"):
            if ref!=arm:
                a=[r for r in pairs if (r["depth"],r["mode"],r["source"])==(j,arm,ref)]
                diffs.append(pooled(a,"source mode depth".split()))
    table("macro.csv",out)
    table("effects.csv",diffs)
    table("product.csv",q)
    table("product-effects.csv",pairs)
    dump_metrics(metrics)
    save("summary.json",dict(index=index,products=P,n=506,taps=TAPS,arms=ARMS,
         comparison="Arm minus source. Mass is a FP32 probe averaged over queries and heads of a global layer.",
         to_full="Absolute distance to original complete 784-row heatmap evaluated on selected cells only.",
         changed="Top-two means different from aligned. Check err_max, decisions, and ties separately.",
         actual="Uses full computation for missing K/V. Top-two selection and output remain restricted."))


if __name__=="__main__":
    main()
