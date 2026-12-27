"""Aggregate paired shifts by item before any product-conditioned resampling."""
from collections import defaultdict
import csv
import numpy as np
from blind.guard import PRODUCTS
from common import OUT,expired,save,parent_file
from reexpand.split_cross import draw,BOOT
from scorecard import parents,read,table,dump_metrics,metric
from shiftphase.design import MODES,SHIFTS,sources
from shiftphase.reduce import retention,simple

SIGNS={"base":[0],"x1":[5,6],"x7":[1,2],"x14":[3,4],"x28":[7,8],"y7":[9,10],
       "edge7":[11,12],"frame0":[13],"frame7":[14],"frame14":[15],"frame28":[16]}
MACRO=("m14","m14_half","roc05","roc05_half","cut_sigma","sd_ratio")
PAIRED=("half","micro","fp","pure","jcover","gain","loss","flip","overlap","miss_first","absolute_score",
        "fp_new","fp_lost","pure_new","pure_lost","tiny_new","tiny_lost","inner_loss","inner_gain")
SEED=7101

def family():
    for name,js in SIGNS.items():
        for slot in (["base"] if name in ("base","frame0") else ["Q","R","QR"]):
            for t in ("fit","lock"):
                yield name,slot,t,js

def combine(data):
    a=defaultdict(list)
    for row in data:
        key=tuple(row[k] for k in ("mode","product","index","condition","t"))
        a[key].append(row)
    out=[]
    for mode in MODES:
        for name,slot,t,js in family():
            temp=[]
            for p in PRODUCTS:
                rows=[]
                for j in js:
                    record,=a[mode,p,str(j),slot,t]
                    assert [record["kind"],int(record["dy"]),int(record["dx"])]==list(SHIFTS[j])
                    rows.append(record)
                major=list(record)[list(record).index("original_cut"):]
                numbers=("n","tiny","normal",*major)
                vals={k:float(np.mean([float(r[k]) for r in rows])) for k in numbers}
                vals["cut_abs"]=np.mean([abs(float(r["cut_sigma"])) for r in rows])
                temp.append(dict(mode=mode,view=name,arm=slot,t=t,product=p,**vals))
            out.extend(temp)
            meta=dict(mode=mode,view=name,arm=slot,t=t,product="all")
            for k in (*numbers,"cut_abs"):
                if k in ("original_cut","own_cut"):
                    continue
                fn=np.mean if k in (*MACRO,"cut_abs") else np.sum
                meta[k]=fn([r[k] for r in temp])
            assert meta["tiny"]==213 and meta["normal"]==231 and meta["n"]==506
            out.append(meta)
    for r in out:
        r["region_recall"]=r["overlap"]/r["tiny"]
        r["recall_norm"]=r["overlap_neg"]/r["normal"]
        r["retained_both"]=r["overlap_common"]/max(r["common"],1)
        r["sigma_diff"]=r["absolute_score"]/r["tiny"]
        r["sigma_norm"]=r["absolute_score_neg"]/r["normal"]
        r["turnover"]=r["fp_new"]+r["fp_lost"]
        r["both_delta"]=r["common_gain"]-r["common_loss"]
        r["pure_flip"]=r["pure_new"]+r["pure_lost"]
        r["tiny_flip"]=r["tiny_new"]+r["tiny_lost"]
        r["tiny_recall"]=r["micro"]/r["tiny"]
    return out

def plan():
    for mode in MODES:
        for arm in ("Q","R","QR"):
            for t in ("fit","lock"):
                for i,j in (("x7","base"),("x1","base"),("x14","base"),("x28","base"),("x7","x14"),("x14","x28"),
                            ("edge7","x7"),("y7","x7"),("frame7","frame14"),("frame14","frame28")):
                    yield "view",(mode,i,arm,t),(mode,j,"base" if j=="base" else arm,t)
        for view in ("x7","x14","x28","y7","frame7","frame14","frame28"):
            for t in ("fit","lock"):
                for arm in ("Q","R"):
                    yield "side",(mode,view,"QR",t),(mode,view,arm,t)
            for arm in ("Q","R","QR"):
                yield "ruler",(mode,view,arm,"fit"),(mode,view,arm,"lock")
    for arm in ("Q","R","QR"):
        for t in ("fit","lock"):
            for view in SIGNS:
                if view not in ("base","frame0"):
                    yield "compressed",(MODES[0],view,arm,t),("784",view,arm,t)

def by_product(p,dev,jobs,lookup,rng):
    expired()
    res={}
    for mode,job in jobs.items():
        assert [r["id"] for r in dev]==read(job,p+".json")["ids"]
        with np.load(parent_file(job,p+".npz")) as f:
            for name,arm,t,js in family():
                key=mode,name,arm,t
                members=[]
                for j in js:
                    a=np.stack([f[f"{j}.{arm}.{t}."+k] for k in PAIRED],axis=1).astype(float)
                    members.append(a)
                v=np.mean(members,axis=0)
                res[key]=v
                np.testing.assert_allclose(v.sum(0),[lookup[(*key,p)][k] for k in PAIRED],rtol=0,atol=1.e-8)
    return res,draw(rng,dev).astype(float)


def first_stage(res,mode,name,arm,t):
    def value(view):
        return res[mode,view,arm,t]
    if name=="period":
        return value("x14")-value("x28")
    if name=="halfphase":
        return value("x7")-value("x14")
    if name=="frameperiod":
        return value("frame14")-value("frame28")
    raise ValueError(name)


def contrasts(values,weights):
    index=[dict(kind=k,a=".".join(a),b=".".join(b)) for k,a,b in plan()]
    diffs=[values[a]-values[b] for _,a,b in plan()]
    for name in ("period","halfphase","frameperiod"):
        for arm in ("Q","R","QR"):
            for t in ("fit","lock"):
                index.append(dict(kind="interaction",a=".".join(("mean",name,arm,t)),b=".".join(("784",name,arm,t))))
                diffs.append(first_stage(values,"mean",name,arm,t)-first_stage(values,"784",name,arm,t))
    mat=np.stack(diffs,axis=1)
    assert mat.shape==(506,len(index),len(PAIRED))
    boot=(weights@mat.reshape(506,-1)).reshape(BOOT,len(index),len(PAIRED))
    a,b=np.percentile(boot,[2.5,97.5],axis=0)
    avg=mat.sum(0)
    for k,item in enumerate(index):
        for i,label in enumerate(PAIRED):
            item.update({label:avg[k,i],label+"_lo":a[k,i],label+"_hi":b[k,i]})
    return index


def main():
    raw=parents()
    jobs={read(r)["mode"]:r for r in raw[3:6]}
    assert set(jobs)==set(MODES)
    rows=[]
    for mode,job in jobs.items():
        assert read(job)["verified"]==506 and read(job)["conditions"]==94
        with parent_file(job,"by.csv").open() as f:
            rows.extend(csv.DictReader(f))
    by=combine(rows)
    signed=rows
    lookup={(r["mode"],r["view"],r["arm"],r["t"],r["product"]):r for r in by}
    assert len(lookup)==len(by)
    rng=np.random.default_rng(SEED)
    stats=[];weights=[]
    for p,(rows,_) in sources(raw[0]).items():
        values,w=by_product(p,rows[16:],jobs,lookup,rng)
        stats.append(values)
        weights.append(w)
    v={k:np.concatenate([a[k] for a in stats]) for k in stats[0]}
    paired=contrasts(v,np.concatenate(weights,axis=1))
    per=[r for r in by if r["product"]!="all"]
    whole=[r for r in by if r["product"]=="all"]
    for r in whole:
        if r["t"]=="fit":
            continue
        a=lookup[r["mode"],r["view"],r["arm"],"fit","all"]
        assert a["half"]-r["half"]==a["threshold_net"]+r["vh_net"]
    table("by.csv",per)
    table("all.csv",whole)
    table("contrast.csv",paired)
    retention(jobs["mean"],SIGNS)
    simple(whole,per,paired,signed)
    metrics=[]
    for r in whole:
        if r["t"]=="fit" and r["arm"] in ("QR","base") and r["view"] in ("base","x7","x14","x28"):
            key=".".join(r[x] for x in ("mode","view","arm","t"))
            for field in ("half","flip","micro","fp"):
                metrics.append(metric("DINO71a","dev",key,field,r[field],"items","all.csv"))
    dump_metrics(metrics)
    save("summary.json",dict(jobs=jobs,design=SIGNS,draws=BOOT,seed=SEED,columns=PAIRED,rows=len(whole),
      comparisons=len(paired),scope="Paired dev items; bank, product mix and same-condition T16 fixed. No holdout."))

if __name__=="__main__":
    main()
