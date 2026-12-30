"""S5. Paired whole-product comparison of cropped and original vision computation."""
import argparse
from collections import defaultdict
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_crop_check as c, inc_stats as stats, inc_geom_fuse as geom
from .inc_account import table
from . import inc_cascade_check as audit, inc_crop as crop
from .config import digest
from .runlog import write_json

TARGETS=(10,5)


def load(root):
    hashes={}
    _,_,manifest=audit.cohort(root/"dataset/data",hashes)
    path=root/"summary/crop"
    data=defaultdict(dict)
    for z in audit.rows(path,manifest,hashes):
        arm,pid=z["arm"],z["pair_id"]
        assert pid not in data[arm]
        data[arm][pid]=z
    assert len(data)==16
    costs=list(audit.rows(path,manifest,hashes,"cost.csv"))
    anc={}
    for z in audit.rows(root/"summary/geom-fuse",manifest,hashes):
        if z["arm"] in crop.ROUTES and z["method"] in ("m","m+g16") and z["policy"]=="batch":
            key=z["support"],z["arm"],z["method"],z["pair_id"]
            assert key not in anc
            anc[key]=z
    assert len(anc)==8*len(next(iter(data.values())))
    return hashes,data,costs,anc


def cost_summary(costs):
    groups=defaultdict(list)
    for z in costs:
        for side in (z["role"],"all"):
            groups[z["route"],z["support"],side].append(z)
    def col(k):
        return np.array([float(u[k]) for u in rows])
    result=[]
    for (route,s,role),rows in sorted(groups.items()):
        n=col("windows")
        d=dict(route=route,support=s,role=role,n=len(n),min=n.min(),max=n.max(),mean=n.mean(),median=np.median(n))
        for k in ("h31","control","sparse","support","sparse_vs_control","support_vs_control"):
            d[k+"_any"]=int((col(k+"_changed")>0).sum())
            d[k+"_peak"]=col(k+"_max_abs").max()
            for suffix in ("_changed","_changed_rows","_total"):
                d[k+suffix]=int(col(k+suffix).sum())
        for k in ("sparse","support"):
            counts=col("prefix")+col("local")+col("global_"+k)
            assert np.all(counts==24*2304+7*64*n+(n*64 if k=="sparse" else 2304))
            d[k+"_mean_patches"]=counts.mean()
            d[k+"_mean_merger"]=col("merger_"+k).mean()
            d[k+"_frac_saved"]=1-counts.mean()/(32*2304)
        result.append(d)
    return result


def calibration(active,train,features,groups,batches):
    """LOPO in each batch. 'fixed' reuses both normal statistics and cutoffs of the original arm."""
    n=len(groups)
    assert active.shape==train.shape==(n,2,2)
    decision=np.zeros((n,2,len(TARGETS)),bool)
    seen=np.zeros(n,int)
    for b in np.unique(batches):
        for p in np.unique(groups):
            held=(groups==p)&(batches==b)
            rest=(groups!=p)&(batches==b)
            assert rest.sum()==170 and held.sum()==10
            x,cuts,_,_=geom.fit(train[rest,1,:features],active[held,:,:features])
            decision[held]=x[:,:,None]>[cuts["t"+str(t)] for t in TARGETS]
            seen+=held
    assert (seen==1).all()
    return decision


def events(data,s,r,anc,ci,totals,flips,case_rows):
    base=c.name(s,r,"original")
    ids=sorted(data[base])
    n=len(ids)
    groups,batches=[np.asarray([data[base][i][k] for i in ids]) for k in ("product","batch")]
    decisions={}
    for mode in crop.ARMS:
        a=c.name(s,r,mode)
        assert set(ids)==data[a].keys()
        raw=[data[a][i] for i in ids]
        assert all(x["batch"]==b and x["product"]==p for x,b,p in zip(raw,batches,groups,strict=True))
        values=np.array([[[float(z[k]),float(z["g_"+k])] for k in ("v","n")] for z in raw])
        assert values.shape==(n,2,2)
        if mode=="original":
            baseline=values
        assert np.array_equal(values[:,:,1],baseline[:,:,1])
        for method,features in (("m",1),("m+g16",2)):
            for policy,training in (("batch",values),("fixed",baseline)):
                decisions[mode,method,policy]=calibration(values,training,features,groups,batches)
                if mode=="original":
                    check=decisions[mode,method,policy]
                    for i,pid in enumerate(ids):
                        x=anc[s,r,method,pid]
                        for side,k in enumerate(("v","n")):
                            assert baseline[i,side,1]==float(x["g16_"+k])
                            for j,t in enumerate(TARGETS):
                                assert check[i,side,j]==int(x[("hit","fp")[side]+str(t)])
    for (mode,method,policy),d in decisions.items():
        ref=decisions["original",method,policy]
        for j,t in enumerate(TARGETS):
            common=dict(route=r,support=s,mode=mode,arm=c.name(s,r,mode),policy=policy,method=method,target=t)
            change={}
            for side,tag in enumerate(("hit","fp")):
                y,x=d[:,side,j],ref[:,side,j]
                change[tag]=int(y.sum())
                change[tag+"_added"]=int((y&~x).sum())
                change[tag+"_lost"]=int((x&~y).sum())
                assert change[tag]==int(x.sum())+change[tag+"_added"]-change[tag+"_lost"]
                if method=="m" and policy=="batch":
                    record=ci[common["arm"],"batch_"+tag+str(t)]
                    assert abs(record["value"]-y.mean())<1e-9
            totals.append(dict(**common,n=n,**change))
            for i,pid in enumerate(ids):
                mask=tuple(map(int,d[i,:,j]))
                old=tuple(map(int,ref[i,:,j]))
                row=dict(**common,pair_id=pid,product=groups[i],batch=batches[i],code=data[base][pid]["code"],
                         hit=mask[0],fp=mask[1],orig_hit=old[0],orig_fp=old[1])
                case_rows.append(row)
                if mask!=old:
                    flips.append(row)


def summarize(data,costs,anc):
    result=defaultdict(list)
    result["cost"]=cost_summary(costs)
    for s in crop.SUPPORTS:
        for r in crop.ROUTES:
            keys=[c.name(s,r,a) for a in crop.ARMS]
            b={i:z["batch"] for i,z in data[keys[0]].items()}
            ci=stats.estimate({k:data[k] for k in keys},keys[:2],4000,42,batches=b)
            result["paired"].extend(ci)
            points={(x["arm"],x["metric"]):x for x in ci if x["reference"]==""}
            events(data,s,r,anc,points,result["main"],result["flips"],result["cases"])
    return result


def run(root,out):
    assert not out.exists()
    hashes,data,costs,anc=load(root)
    records=summarize(data,costs,anc)
    out.mkdir(exist_ok=False,parents=True)
    sha={}
    for name,rows in records.items():
        f=out/(name+".csv")
        if rows:
            table(f,rows)
        else:
            assert name=="flips"
            f.write_text(",".join(records["cases"][0])+"\n")
        sha[f.name]=digest(f)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),inputs=hashes,sha=sha,
        modules={str(p):digest(p) for p in (__file__,stats.__file__,geom.__file__,c.__file__)},
        primary="m, batch, t10, each support. CI uses matched product resampling with calibration refit",
        fixed="held product receives thresholds of original on the same 17 other products in each batch",
        units="Savings count visual token-block inputs on one query only. No speed measurements.",
        draws=4000,seed=42))
    print(out,{k:len(v) for k,v in records.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(**vars(p.parse_args()))
