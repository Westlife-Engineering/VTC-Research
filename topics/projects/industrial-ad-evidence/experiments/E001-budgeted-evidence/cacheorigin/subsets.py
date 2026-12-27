"""X04d. Complete retrieval sublibraries, paired with identical background and windows."""
import csv,math
import numpy as np
from common import expired,save,sha,parent_file
from contrast.score import P
from evidence.verify import groups,mask_cells
from scale.audit import record
from scorecard import parents,read,table,metric,dump_metrics
from vision.analyze import reduce

SUPPORTS=("local","global")
SCORES="m14 m14_hit tiny_roc05 auc_all normal normal_peak tiny cut".split()
COUNTS="micro fp tp win tie tiny_hit tiny_hit_alert".split()
ARMS=("U","M","gap")
KEYS=SCORES+COUNTS
AUX=["via_tiny","via_normal"]


def read_input(job,p):
    rows,h,g,refs=groups(p)
    x=np.load(parent_file(job,p+".npy"),allow_pickle=False)
    keep=np.load(parent_file(job,p+"-keep.npy"),allow_pickle=False)
    assert x.shape==(len(rows+h),2,2,96,4,8) and keep.shape==(len(rows+h),196)
    assert keep.dtype==bool and np.all(keep.sum(1)==96) and np.max(x[:, :,1]-x[:,:,0])<=2e-6
    checks=[v for v in csv.DictReader(parent_file(job,"checks.csv").open()) if v["product"]==p]
    for a,b,r,c in zip(x,keep,rows+h,checks,strict=True):
        assert c["id"]==r["id"] and sha(a.tobytes())==c["sha"] and sha(b.tobytes())==c["sel"]
    return rows,h,g,x.transpose(5,1,2,0,3,4).copy(),keep


def prob(n):
    assert n>=14
    return np.array([math.comb(k,14)/math.comb(n,14) for k in range(n+1)])


def product(job,p,raw,by_size,influence,negative):
    rows,h,g,x,keep=read_input(job,p)
    pos,neg=g["pos"],g["neg"]
    counts=mask_cells([rows[i] for i in pos],14)
    tiny=pos[g["tiny"][pos]]
    rank=prob(len(neg))
    loo=prob(len(neg)-1)
    values={}
    for z in range(1,256):
        if z%16==1:
            expired()
        donors=[i for i in range(8) if z&(1<<i)]
        dist=x[donors].min(0).max(-1)
        y=np.full((2,2,len(keep),196),-10000.,np.float32)
        y[:,:,keep]=dist.reshape(2,2,-1)
        for j,support in enumerate(SUPPORTS):
            tags=dict(product=p,bits=z,size=len(donors),support=support)
            score=reduce(y[:,j],2)
            u,m=score
            a=u[tiny,None]>u[neg]
            b=m[tiny,None]>m[neg]
            omit=[]
            for name,mat,v,beats in zip(("U","M"),y[:,j],score,(a,b),strict=True):
                d,_=record(p,392,rows,g,counts,mat,name,2)
                d.update(normal=v[neg].mean(),normal_peak=v[neg].max(),tiny=v[tiny].mean())
                assert abs(rank[beats.sum(1)].mean()-d["m14"])<1.e-12
                omit.append(loo[beats.sum(1)[:,None]-beats].mean(0))
                row=dict(**tags,arm=name,**{k:d[k] for k in KEYS})
                raw.append(row)
                values[support,z,name]=row
            diff={k:values[support,z,"U"][k]-values[support,z,"M"][k] for k in KEYS}
            cross=rank[(u[tiny,None]>m[neg]).sum(1)].mean()-rank[(m[tiny,None]>u[neg]).sum(1)].mean()
            diff["via_tiny"]=(diff["m14"]+cross)/2
            diff["via_normal"]=diff["m14"]-diff["via_tiny"]
            row=dict(**tags,arm="gap",**diff)
            raw.append(row)
            values[support,z,"gap"]=row
            row["excluded"]=omit[0]-omit[1]
            assert abs(row["excluded"].mean()-diff["m14"])<1.e-10
    for support in SUPPORTS:
        for n in range(1,9):
            masks=[z for z in range(1,256) if z.bit_count()==n]
            for arm in ARMS:
                q=[values[support,z,arm] for z in masks]
                fields=KEYS+(AUX if arm=="gap" else [])
                avg={k:np.mean([r[k] for r in q]) for k in fields}
                lo=min(q,key=lambda r:r["m14"]);hi=max(q,key=lambda r:r["m14"])
                by_size.append(dict(product=p,support=support,size=n,arm=arm,n_subsets=len(q),**avg,
                    low=lo["m14"],high=hi["m14"],low_mask=lo["bits"],high_mask=hi["bits"]))
            for i in range(8):
                if n==8:
                    break
                pairs=[z for z in masks if not z&(1<<i)]
                for arm in ARMS:
                    diffs={k:np.mean([values[support,z|1<<i,arm][k]-values[support,z,arm][k]
                                      for z in pairs]) for k in ("m14","micro","fp")}
                    influence.append(dict(product=p,support=support,slot=i+1,before=n,arm=arm,**diffs))
        for t,idx in enumerate(neg):
            gap=values[support,255,"gap"]
            lo=gap["excluded"][t]
            half=np.mean([values[support,z,"gap"]["excluded"][t] for z in range(1,256) if z.bit_count()==4])
            negative.append(dict(product=p,support=support,dev_index=int(idx),gap8=lo,gap4=half,
                                 interaction=lo-half,change=lo-gap["m14"]))
        for z in range(1,256):
            del values[support,z,"gap"]["excluded"]
    print(p,len(neg),len(tiny),flush=True)


def main():
    index={p:r for r in parents()[:2] for p in read(r)["index"]}
    assert set(index)==set(P)
    raw=[];by_size=[];influence=[];negative=[]
    for p in P:
        product(index[p],p,raw,by_size,influence,negative)
    macro=[];metrics=[]
    for support in SUPPORTS:
        for n in range(1,9):
            for arm in ARMS:
                rows=[r for r in by_size if (r["size"],r["arm"],r["support"])==(n,arm,support)]
                fields=KEYS+(AUX if arm=="gap" else [])
                assert len(rows)==6
                avg={k:(np.sum if k in COUNTS else np.mean)([r[k] for r in rows]) for k in fields}
                y=np.array([r["m14"] for r in rows])
                deleted=(y.sum()-y)/5
                macro.append(dict(support=support,size=n,arm=arm,**avg,
                    low=np.mean([r["low"] for r in rows]),high=np.mean([r["high"] for r in rows]),
                    drop_min=deleted.min(),drop_max=deleted.max()))
                if n in (1,4,8):
                    print(support,n,arm,*(round(avg[k],5) for k in ("m14","micro","fp","win")))
                metrics.append(metric("X04d","six-dev",f"{support}.{n}.{arm}",
                    "m14_gap" if arm=="gap" else "m14",avg["m14"],"fraction","macro.csv"))
    assert len(raw)==6*255*2*3
    table("macro.csv",macro)
    table("product.csv",by_size)
    table("all.csv",raw)
    table("influence.csv",influence)
    table("negative.csv",negative)
    dump_metrics(metrics)
    save("summary.json",dict(index=index,n=506,depth=23,subsets=255,
        rows=len(raw),unit="One subset per product across all queries and fit. Macro product means or total counts.",
        influence="Fixed donor, mean of each n -> n+1 addition among n-subsets without that donor.",
        negative="Remove one development normal from m14 comparisons. Same query features and trainfit thresholds."))


if __name__=="__main__":
    main()
