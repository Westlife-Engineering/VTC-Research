"""D36i. Control the number of extra reads after compulsory decisions, including B11."""
import csv
import numpy as np
from common import expired,parent_file,save
from contrast.score import P
from depthbudget.cache import labels
from depthbudget.dense import evaluate,need
from depthbudget.design import ranks,shapes
from evidence.verify import groups,mask_pixels
from mapfusion.subpixel import SUB
from reviewpath.audit import pairs
from scorecard import parents,read,table
from smalltower.pairs import cutoff_law


def condition(p,dev,raw,tiny,neg,areas,side,j,k,mode):
    def standard(key):
        z=raw[key]
        return (z-z[:16].mean())/z[:16].std()
    x=standard("280.g2.12")
    y=standard(f"{side}.far32.{j}")
    z=evaluate(x,y,mode)
    t,mass=cutoff_law(z[16:][neg])
    cut=np.r_[max(z[:16]),t][:,None]
    req=need(x[16:],cut,mode)
    flag=z[16:]>cut
    assert np.array_equal(np.where(req,.5*(x[16:]+y[16:]),x[16:])>cut,flag)
    paid=flag&~req
    assert not np.any(paid&(x[16:]<=cut))
    first=areas["280.g2.12"]
    late=areas[f"{side}.far32.{k}"]
    ok=flag[:,tiny]
    in_gate=req[:,tiny]
    def count(use):
        return np.where(use,late,first)*ok
    first_only=count(False);mandatory=count(in_gate);extra=count(True)
    q=paid.sum(1)/np.maximum(1,(~req).sum(1))
    expected=(mandatory>=.5)*(1-q[:,None])+(extra>=.5)*q[:,None]
    toss=ranks(p,len(dev),256)
    order=np.where(req[0],len(dev)+toss,toss).argsort(1).argsort(1)
    opt=order<paid[0].sum()
    assert not (req[0]&opt).any()
    assert np.all((req[0]|opt).sum(1)==(req[0]|paid[0]).sum())
    success=np.where(opt[:,tiny],extra[0],mandatory[0])>=.5
    total=success.sum(1)
    # Compulsory high queries always reach j. All guaranteed positive
    # cases need only k. When k<j, positive compulsory images pay both.
    blocks=req.sum(1)*j+paid.sum(1)*k+(req&flag).sum(1)*max(0,k-j)
    queries=(req|paid).sum(1)+(req&flag).sum(1)*(j!=k)
    row=dict(product=p,side=side,judge=j,report=k,mode=mode,calls=req[0].sum(),paid=paid[0].sum(),
             normal=req[0,neg].sum(),normal_paid=paid[0,neg].sum(),micro=flag[0,tiny].sum(),fp=flag[0,neg].sum(),
             queries=queries[0],blocks=blocks[0],overlap=(req[0]&flag[0]).sum(),
             m14_calls=mass@(req|paid)[1:].mean(1),m14=mass@ok[1:].mean(1),
             shuffled=expected[0].sum(),draw=total[0],m14_shuffle=mass@expected[1:].mean(1))
    for name,c in dict(first=first_only,gate=mandatory,positive=extra).items():
        row[name]=(c[0]>=.5).sum()
        row["m14_"+name]=mass@(c[1:]>=.5).mean(1)
        row["cover_"+name]=mass@c[1:].mean(1)
    return row,total


def main():
    job,prior,service=parents()[:3]
    assert read(prior)["source"]==job and read(service)["quality"]==prior
    with parent_file(service,"by.csv").open() as f:
        expected={(v["product"],v["arm"]):v for v in csv.DictReader(f)}
    by=[];totals={}
    for p in P:
        expired()
        dev=groups(p)[0][16:]
        ids,raw,_,where=labels(job,p)
        assert ids[16:]==[r["id"] for r in dev]
        neg=np.array([i for i,r in enumerate(dev) if not r["label"]])
        with np.load(parent_file(prior,p+".npz")) as f:
            tiny=f["tiny"]
            area={k:f[k][:,1] for k in where if k in f}
        low=[]
        for i in tiny:
            r=dev[i]
            y,x=mask_pixels(r["mask_path"],r["mask_sha256"])
            m=y*1024+x
            c=where["280.g2.12"][i]
            pix=pairs(dict(side=280,center=c,style=shapes(c,20*SUB),digest=None),{},{})
            low.append(np.isin(pix,m,assume_unique=True).sum()/len(m))
        area["280.g2.12"]=np.array(low)
        for side in (588,784):
            for j in (11,12):
                for k in (11,12):
                    for mode in ("r05","r15"):
                        row,draw=condition(p,dev,raw,tiny,neg,area,side,j,k,mode)
                        if j==12 and mode=="r15" and (k==12 or side==784):
                            suffix="positive"+str(side) if k==12 else "back784"
                            prev=expected[p,"280.g2.12.r15."+suffix]
                            assert row["positive"]==int(prev["half2048"]) and row["fp"]==int(prev["fp"])
                            assert np.isclose(row["m14_positive"],float(prev["m14_half"]))
                            if k==12 and side==784:
                                old=expected[p,"280.g2.12.r15.draw784"]
                                assert row["draw"]==int(old["half2048"]) and np.isclose(row["shuffled"],float(old["shuffle_half"]))
                        by.append(row)
                        totals.setdefault((side,j,k,mode),[]).append(draw)
    reports=[]
    for spec,draws in totals.items():
        keys=("side","judge","report","mode")
        group=[r for r in by if tuple(r[k] for k in keys)==spec]
        assert len(group)==6
        row=dict(zip(keys,spec,strict=True))
        for name in group[0]:
            if name!="product" and name not in keys:
                agg=np.mean if name.startswith(("m14","cover")) else np.sum
                row[name]=agg([r[name] for r in group])
        counts=np.sum(draws,axis=0)
        row["lo"],row["hi"]=np.percentile(counts,[2.5,97.5])
        row["mean"]=counts.mean()
        reports.append(row)
    table("summary.csv",reports)
    table("by.csv",by)
    save("summary.json",dict(source=job,quality=prior,service=service,arms=len(reports),draws=256))

if __name__=="__main__":
    main()
