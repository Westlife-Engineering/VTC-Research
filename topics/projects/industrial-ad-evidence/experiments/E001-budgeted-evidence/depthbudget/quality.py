"""D36c. Match returned pixels and assess both alert and localization for every exit."""
import csv
import numpy as np
from common import OUT,expired,save,parent_file
from scorecard import parents,read,table
from evidence.verify import groups,mask_pixels
from contrast.score import P
from depthbudget.design import design,data,derive,ranks,choose,shapes
from mapfusion.subpixel import SUB
from mapfusion.area import pixel_set
from reviewpath.cpu import Review


def coverage(p,items,tiny,where,engine):
    masks=[]
    for i in tiny:
        r=items[i]
        y,x=mask_pixels(r["mask_path"],r["mask_sha256"])
        masks.append(1024*y+x)
    values={}
    for tag,centers in where.items():
        expired()
        n=int(tag.split(".")[0])//14*SUB
        scores=[]
        for j,i in enumerate(tiny):
            pair=centers[i]
            circle=engine(pair,n,"circle")
            shape=shapes(pair,n)
            axis=engine(pair,n,shape) if shape!="circle" else circle
            if j%17==0:
                np.testing.assert_array_equal(circle,pixel_set(pair,n,2048))
            scores.append([np.isin(k,masks[j],assume_unique=True).sum()/len(masks[j]) for k in (circle,axis)])
        values[tag]=np.array(scores)
    np.savez_compressed(OUT/(p+".npz"),tiny=tiny,**values)
    return values


def main():
    job,prior=parents()[:2]
    assert read(job)["source"]==prior
    with parent_file(prior,"by.csv").open() as f:
        check={(r["product"],r["side"],r["key"],r["depth"],r["mode"]):r for r in csv.DictReader(f)}
    engine=Review()
    records=[];control=[];arms=list(design())
    for p in P:
        expired()
        items=groups(p)[0][16:]
        tiny=np.array([i for i,r in enumerate(items) if r["tiny"] and r["label"]])
        neg=np.array([i for i,r in enumerate(items) if not r["label"]])
        ids,raw,pairs,where=data(p,job)
        assert ids[16:]==[r["id"] for r in items]
        areas=coverage(p,items,tiny,where,engine)
        ranks_ref=ranks(p,len(items),256)
        for a in arms:
            t,mass,x,z,flag,req=derive(a,raw,neg)
            old=check[p,str(a.side),a.key,str(a.depth),a.mode]
            assert flag[0,tiny].sum()==int(old["micro"]) and req[0].sum()==int(old["calls"])
            alarm,call,last=choose(a,x,t,flag,req,ranks_ref[0])
            low=areas[a.first];high=areas[a.last]
            val=np.where(last[:,tiny,None],high,low)*alarm[:,tiny,None]
            cover=val[:,:,1];half=cover>=.5
            row=dict(product=p,arm=a.name,side=a.side,key=a.key,depth=a.depth,mode=a.mode,route=a.route,
                 n=len(tiny),fp=alarm[0,neg].sum(),micro=alarm[0,tiny].sum(),calls=call[0].sum(),
                 early=(alarm[0]&~last[0]).sum(),normal=call[0,neg].sum(),m14=mass@alarm[1:,tiny].mean(1),
                 m14_half=mass@half[1:].mean(1),m14_cover=mass@cover[1:].mean(1),circle=(val[0,:,0]>=.5).sum(),
                 half=half[0].sum(),hit=(cover[0]>0).sum(),capture=cover[0].sum())
            records.append(row)
            if a.route=="draw":
                toss=ranks_ref<req[0].sum()
                pred=np.where(toss,flag[0],x>t[0])
                val=np.where(toss[:,tiny,None],high,low)*pred[:,tiny,None]
                assert pred[:,tiny].sum(1).mean()==float(old["shuffled"])
                for j in range(len(toss)):
                    control.append(dict(product=p,arm=a.name,rep=j,micro=pred[j,tiny].sum(),fp=pred[j,neg].sum(),
                           half=(val[j,:,1]>=.5).sum(),circle=(val[j,:,0]>=.5).sum()))
        print(p,len(records),flush=True)
    aggregate=[]
    for a in arms:
        sub=[r for r in records if r["arm"]==a.name]
        row={k:sub[0][k] for k in ("arm","side","key","depth","mode","route")}
        for k in sub[0]:
            if k=="product" or k in row:
                continue
            v=[r[k] for r in sub]
            row[k]=np.mean(v) if k.startswith("m14") else np.sum(v)
        assert row["n"]==213
        row["capture"]/=213
        if a.route=="draw":
            reps=[r for r in control if r["arm"]==a.name]
            for key in ("micro","fp","half","circle"):
                totals=np.array([r[key] for r in reps]).reshape(6,256).sum(0)
                assert totals[0]==row[key]
                row[key+"_shuffle"]=totals.mean()
                row[key+"_lo"],row[key+"_hi"]=np.percentile(totals,[2.5,97.5])
        aggregate.append(row)
    table("summary.csv",aggregate)
    table("by.csv",records)
    table("draw.csv",control)
    save("summary.json",dict(source=job,n=506,tiny=213,arms=len(aggregate),review=engine.meta))
if __name__=="__main__":
    main()
