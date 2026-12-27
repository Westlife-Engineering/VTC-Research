"""DINO57d. Workpiece-level comparisons conditional on the eight support groups."""
import numpy as np
from common import parent_file,expired,save
from contrast.score import P
from evidence.verify import groups
from reexpand.allocation import labels
from reexpand.robust import chances
from reexpand.sensitivity import avg,FIX,joint_delta,load
from reexpand.split_cross import draw,BOOT
from reexpand.stage import Route
from reexpand.stream_score import comparisons,OLD
from reexpand.streamline import designs,switch
from scorecard import parents,read,table,metric,dump_metrics

LOW=Route(784,11,3,11,98,"mean").name
NATIVE=Route(784,11).name
FIXED=[LOW,NATIVE]
BASE=[r.name for r in designs()["base"]+designs()["timing"]]+[c.arm for c in OLD]
HEAD=FIX+("pairs","T_half512","R30_half512","R30c_fp","R30_tp","roc05_half")
EVENTS=("half","micro","fp","pure","tp","cover","all_half")


def pairs():
    c=designs()["base"]
    for kind,a,b in comparisons():
        yield kind,a,b
    for t in range(1,8):
        a=switch(392,98,t).name
        for b in (LOW,OLD[0].arm,OLD[1].arm,NATIVE):
            if t==4 and b in (OLD[0].arm,OLD[1].arm):
                continue
            yield "switch",a,b
    for t in (2,3,4,5,6,7):
        yield "first",switch(392,98,1).name,switch(392,98,t).name
    for t in (2,3,4,5,6):
        yield "last",switch(392,98,7).name,switch(392,98,t).name
    for i in (0,1,2,4,6,7):
        yield "vs_native",c[i].name,NATIVE


def one(p,job,old,fold,plans):
    rows,h,g,_=groups(p)
    dev=rows[16:]
    pos,tiny=labels(dev)
    sel=slice(16,len(rows))
    meta=read(job,p+".json")
    assert meta==read(old,p+".json") and meta["ids"]==[r["id"] for r in rows+h]
    raw={};out=[];work=[]
    for src,arms in ((job,BASE),(old,FIXED)):
        with np.load(parent_file(src,p+".npz")) as f:
            for k in arms:
                s=f[k+".s"]
                q=f[k+".q"][:,1]
                assert len(s)==len(meta["ids"])+56 and len(q)==len(dev)
                prob=chances(s[sel],s[-56:],30,2)
                half=q[:,1]
                per=np.column_stack((prob*half,prob*tiny,prob*(~pos),half,prob*pos,prob*q[:,2],prob*q[:,3]))
                raw[k]=(s,q,per)
    for kind,a,b in plans:
        x,u,v=raw[a]
        y,w,z=raw[b]
        d=joint_delta(pos,tiny,(x[sel],x[-56:],u),(y[sel],y[-56:],w))
        delta=v-z
        for k,t in zip(EVENTS,delta.sum(0),strict=True):
            assert np.isclose(t,d.setdefault(k,t))
        d["T_half"]=(x[sel]>x[:16].max())@u[:,1]-(y[sel]>y[:16].max())@w[:,1]
        d["strict"]=chances(x[sel],x[-56:],30,1)@u[:,1]-chances(y[sel],y[-56:],30,1)@w[:,1]
        out.append(d)
        work.append(delta)
    return dev,out,np.stack(work,1)


def main():
    jobs=parents()[:8]
    old=parents()[8:16]
    assert [read(k)["fold"] for k in jobs]==[read(k)["fold"] for k in old]==list(range(8))
    plans=list(pairs())
    assert len(plans)==len({(a,b) for _,a,b in plans}) and all(a!=b for _,a,b in plans)
    rows=[]
    for j,r in zip(jobs,old,strict=True):
        for src,wanted in ((j,BASE),(r,FIXED)):
            section={v["arm"]:v for v in load(src,HEAD)}
            rows.extend([section[a] for a in wanted])
    rng=np.random.default_rng(5704)
    batches=[];units=[];weights=[]
    for p in P:
        values=[];cols=[]
        for fold,(j,r) in enumerate(zip(jobs,old,strict=True)):
            expired()
            dev,v,u=one(p,j,r,fold,plans)
            keys=list(v[0])
            values.append(np.array([[row[k] for k in keys] for row in v]))
            cols.append(u)
        weights.append(draw(rng,dev))
        units.append(np.mean(cols,axis=0))
        batches.append(np.stack(values))
        print(p,len(v),flush=True)
    mat=np.stack(batches)
    byfold=mat.sum(0)
    byfold[:,:,keys.index("half_ratio")]/=6
    byproduct=mat.mean(1)
    obs=byfold.mean(0)
    total=np.concatenate(units)
    idx=np.concatenate(weights,axis=1)
    assert idx.shape==(BOOT,506) and np.all(idx.sum(1)==506)
    assert total.shape==(506,len(plans),len(EVENTS))
    sims=(idx@total.reshape(506,-1)).reshape(BOOT,len(plans),-1)
    macro=avg(rows,HEAD,extremes=("R30_half2048","R30_fp"))
    allrows=[v for v in macro if v["scope"]=="all"]
    by={r["arm"]:r for r in allrows}
    effects=[];products=[];powers=[]
    for i,(kind,a,b) in enumerate(plans):
        d=dict(contrast=kind,arm=a,ref=b,**dict(zip(keys,obs[i],strict=True)))
        for k in ("m14","m14_half","win","positions","pairs","R30_half512","roc05_half"):
            d[k]=by[a][k]-by[b][k]
        for k,q in (("half","R30_half2048"),("pure","pure"),("fp","R30_fp"),("micro","R30_micro"),
                    ("all_half","R30_all_half2048"),("strict","R30c_half2048")):
            assert abs(d[k]-(by[a][q]-by[b][q]))<1.e-9
        for z,k in enumerate(EVENTS):
            f=byfold[:,i,keys.index(k)]
            w=byproduct[:,i,keys.index(k)]
            np.testing.assert_allclose(total[:,i,z].sum(),d[k],atol=1.e-9)
            d[k+"_lo"],d[k+"_hi"]=np.quantile(sims[:,i,z],[.025,.975])
            d[k+"_positive"]=sum(f>1.e-9)
            d[k+"_products"]=sum(w>1.e-9)
            d[k+"_other"]=f[1:].mean()
            d[k+"_min_loo"]=w.sum()-w.max()
        effects.append(d)
        if kind in ("first","last"):
            for j,p in enumerate(P):
                products.append(dict(contrast=kind,arm=a,ref=b,product=p,**dict(zip(keys,byproduct[j,i],strict=True))))
        if kind in ("first","last","matched","switch"):
            for j in range(8):
                powers.append(dict(contrast=kind,arm=a,ref=b,fold=j,
                    **{k:byfold[j,i,keys.index(k)] for k in (*EVENTS,"strict","T_half")}))
    table("macro.csv",macro)
    table("all.csv",allrows)
    table("folds.csv",rows)
    table("paired.csv",effects)
    table("products.csv",products)
    table("replication.csv",powers)
    save("summary.json",dict(jobs=jobs,controls=old,seed=5704,draws=BOOT,comparisons=len(effects),
        design="Original fold used to identify non-monotonicity. Report 7 others and all paired. Conditional on fixed banks.",
        endpoint="R30 simultaneous alert and half tiny defect covered. Mean per workpiece before stratified bootstrap."))
    dump_metrics([metric("DINO57d","six-dev",v["arm"],"R30_half",v["R30_half2048"],"items","all.csv") for v in allrows])


if __name__=="__main__":
    main()
