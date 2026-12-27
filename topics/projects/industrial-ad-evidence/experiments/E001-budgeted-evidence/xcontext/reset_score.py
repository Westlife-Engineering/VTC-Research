"""X03. Matched fixed budgets and pixel-threshold refresh counts."""
import csv
import numpy as np
from common import expired,save,sha,parent_file
from contrast.score import P
from earlywin.width import load as kload,FILL
from earlywin.core import SIZES
from evidence.verify import mask_cells
from scale.audit import record,effect,macro,pooled
from scorecard import parents,read,table,metric,dump_metrics
from vision.analyze import reduce
from xcontext.reset import TAPS,PLANS,LABELS,PIXELS


def load(run):
    cfg=read(run,"design.json")
    p,rows,h,g,refs,ctrl=kload(cfg["k21"])
    assert cfg["product"]==p and cfg["ids"]==[r["id"] for r in rows+h]
    assert cfg["plans"]==[list(z) for z in PLANS] and cfg["taps"]==list(TAPS)
    assert [r["id"] for r in refs]==cfg["refs"]
    a=np.load(parent_file(run,"maps.npy"),allow_pickle=False)
    b=np.load(parent_file(run,"pixel.npy"),allow_pickle=False)
    checks=list(csv.DictReader(parent_file(run,"checks.csv").open()))
    assert a.shape==(len(rows+h),len(PLANS),len(TAPS),196)
    assert b.shape==(len(rows+h),8,16) and np.isfinite(a).all() and np.isfinite(b).all()
    for r,x,y,c in zip(rows+h,a,b,checks,strict=True):
        assert r["id"]==c["id"] and c["sha"]==sha(x.tobytes()) and c["pixel"]==sha(y.tobytes())
    for i,k in enumerate(TAPS):
        for tag,key in (("project.pool","mean384"),("central.pool","fixed384")):
            assert np.array_equal(a[:,LABELS.index(tag),i],ctrl[key,k])
    assert np.all((a!=FILL).sum(-1)>=2)
    assert np.all((a!=FILL)==(a[:,:,:1]!=FILL))
    return p,rows,h,g,a,b,ctrl


def main():
    index={read(r)["product"]:r for r in parents()[:6]}
    assert len(index)==6
    q=[];pairs=[];stats=[];metrics=[]
    labels=(*LABELS,"full")
    compare=[("project.pool",x) for x in labels if x!="project.pool"]
    for i in (0,7):
        for key in ("peak","tau"):
            compare.append((f"{key}{i}.single{i}",f"{key}{i}.pool"))
            if key=="peak":
                compare.append((f"peak{i}.single{i}",f"peak{i}.single{7-i}"))
    compare.extend([("peak0.single0","project.single0"),("peak0.single0","mean0.single0"),
                   ("project0.single0","project.single0"),("project.single0","project.pool"),
                   ("tau0.single0","peak0.single0"),("tau7.single7","peak7.single7")])
    for p in P:
        expired()
        name,rows,h,g,a,b,ctrl=load(index[p])
        assert p==name
        counts=mask_cells([rows[k] for k in g["pos"]],14)
        pos,neg=g["pos"],g["neg"]
        tiny=pos[g["tiny"][pos]];dev=np.arange(16,len(rows))
        logs=dict(ids=[r["id"] for r in rows+h],scores={})
        for off in (4,8,16):
            budget=(b>off*PIXELS)@np.asarray(SIZES)
            for i in range(8):
                width=budget[:,i]
                stats.append(dict(product=p,cut=off,reference=i,items=len(dev),total=width[dev].sum(),
                             normal=width[neg].sum(),tiny=width[tiny].sum(),full=np.sum(width[dev]==784),
                             none=np.sum(width[dev]==0),less=np.sum(width[dev]<=384),median=np.median(width[dev]),
                             p95=np.percentile(width[dev],95)))
        for i,j in enumerate(TAPS):
            entries={}
            for c,mode in enumerate(labels):
                mat=a[:,c,i] if mode!="full" else ctrl["full",j]
                width=(mat!=FILL).sum(-1)*4
                if mode.startswith("tau"):
                    assert np.array_equal(width,(b[:,int(mode[3])]>8*PIXELS)@np.asarray(SIZES))
                else:
                    assert np.all(width==(784 if mode=="full" else 384))
                key=f"{mode}.b{j}"
                logs["scores"][key]=reduce(mat,2).tolist()
                d,v=record(p,392,rows,g,counts,mat,key,2,mode=mode,depth=j)
                cover=(counts*(mat[pos]!=FILL)).sum(-1)>0
                d.update(width_total=width[dev].sum(),normal_rows=width[neg].sum(),full_rows=np.sum(width[dev]==784),
                         cover=cover[g["tiny"][pos]].sum(),cover_all=cover.sum())
                entries[mode]=d,v;q.append(d)
            for first,other in compare:
                pairs.append(dict(product=p,source=first,mode=other,depth=j,**effect(entries[first],entries[other])))
        save(p+".json",logs)
    results=[];diffs=[]
    for j in TAPS:
        for mode in labels:
            s=[r for r in q if r["depth"]==j and r["mode"]==mode]
            d=macro(s,["arm","mode","depth"])
            for k in ("width_total","normal_rows","full_rows","cover","cover_all"):
                d[k]=sum(r[k] for r in s)
            d["width_mean"]=d["width_total"]/506
            d["width_negative"]=d["normal_rows"]/231
            results.append(d)
            if j==23:
                print(mode,*(round(d[k],4) for k in "width_mean m14 tiny_roc05 auc_all micro fp win cover tiny_hit".split()))
            metrics.append(metric("X03","six-dev",d["arm"],"m14",d["m14"],"fraction","macro.csv"))
        for first,second in compare:
            s=[r for r in pairs if (r["depth"],r["source"],r["mode"])==(j,first,second)]
            diffs.append(pooled(s,["source","mode","depth"]))
    total=[]
    for t in (4,8,16):
        for j in range(8):
            a=[r for r in stats if r["reference"]==j and r["cut"]==t]
            assert len(a)==6
            d=dict(cut=t,reference=j)
            for k in ("items","total","normal","tiny","full","none","less"):
                d[k]=sum(r[k] for r in a)
            d.update(width=d["total"]/506,normal_mean=d["normal"]/231,tiny_mean=d["tiny"]/213)
            total.append(d)
    for name,seq in (("macro",results),("effects",diffs),("refresh",total),("product",q),("pairs",pairs),("counts",stats)):
        table(name+".csv",seq)
    dump_metrics(metrics)
    save("summary.json",dict(index=index,n=506,empty=0,taps=TAPS,products=P,labels=labels,
        method="https://arxiv.org/html/2612.28013v1#S4.SS2",
        interpretation="Single-image frozen reset and truncated anomaly readout. Controls at 384 rows select four full and four half windows. No test updates.",
        count="4,8,16 refer to uint8 differences; only 8 used for thresholded forward tests. Less includes <=384."))


if __name__=="__main__":
    main()
