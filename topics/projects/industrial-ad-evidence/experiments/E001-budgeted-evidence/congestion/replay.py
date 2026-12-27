"""D32b. Endogenous backlog versus static and ex-post quota controls."""
import csv
import numpy as np
from common import OUT,expired,parent_file,save
from scorecard import parents,read,table
from flow.simulate import P,fifo
from congestion.schedule import BASE,LOW,FIXED,causal,baseline,match

ONLINE=("feedback","noFeedback","first","alternate","r10","r05")
OFFLINE=("shuffle","closest")
ARMS=(*ONLINE,*OFFLINE,*FIXED)
STREAMS=("dev_log","dev_random","one_random","one_20","one_1000","five_random","five_20","five_1000")
SEED=32026


def outputs(d,gap,limit,jitter):
    x=d["head"];t=d["cut"];p=d["product"];need=d["required"]
    full=d[BASE+".ms"]
    short=d[LOW+".ms"]
    allow,check=causal(full,short,need,gap,limit)
    for arm in ARMS:
        if arm in FIXED:
            svc=d[arm+".ms"]
            call=np.zeros_like(need)
            prediction=d[arm+".flag"]
            dropped=call
        else:
            if arm=="feedback":
                call=allow
            elif arm in OFFLINE:
                call=match(allow,need,p,jitter if arm=="shuffle" else np.abs(x-t))
            else:
                call=baseline(arm,x,t,p)
            assert not np.any(call&~need)
            dropped=need&~call
            svc=np.where(dropped,short,full)
            prediction=np.where(dropped,d["first"],d[BASE+".flag"])
        wait,response=fifo(svc,np.full(len(p),gap))
        if arm=="feedback":
            np.testing.assert_allclose(wait,check,atol=1.e-7,rtol=0)
        yield arm,svc,call,dropped,prediction,wait,response


def measures(service,call,drop,pred,wait,response,d,limit,include):
    pos=d["label"].astype(bool)
    tiny=d["tiny"].astype(bool)
    old=d[BASE+".flag"]
    late=response>limit
    wrong=drop&(d[LOW+".flag"]!=d["first"])
    def num(val):
        return np.sum(val&include,axis=1)
    values=dict(size=include.sum(1),pos=num(pos),neg=num(~pos),tiny=num(tiny),eligible=num(d["required"]),
                 paid=num(call),skipped=num(drop),mismatch=num(wrong),on_time=num(tiny&pred&~late),
                 tiny_hit=num(tiny&pred),late_tiny_hit=num(tiny&pred&late),on_all=num(pos&pred&~late),
                 fn=num(pos&~pred),fp=num(~pos&pred),fp_time=num(~pos&pred&~late),
                 late=num(late),late_normal=num(late&~pos),late_positive=num(late&pos),late_tiny=num(late&tiny),
                 tiny_gain=num(tiny&pred&~old),tiny_loss=num(tiny&~pred&old),
                 fp_gain=num(~pos&pred&~old),fp_loss=num(~pos&~pred&old),flip=num(pred!=old))
    n=include.sum(1)
    assert np.all(n>0) and np.all(n==n[0])
    def subset(x):
        return x[include].reshape(len(n),n[0])
    values.update(mean=subset(service).mean(1),p95=np.percentile(subset(response),95,axis=1),
              wait=subset(wait).mean(1),end=subset(response)[:,-1],peak=subset(response).max(1))
    return values


def report(values):
    v={k:a.mean() for k,a in values.items()}
    for name,numer,denom in (("on_rate","on_time","tiny"),("tpr","tiny_hit","tiny"),
                    ("fpr","fp","neg"),("late_rate","late","size"),("call_rate","paid","size"),
                    ("skip_rate","skipped","eligible"),("all_rate","on_all","pos"),
                    ("late_f","late_normal","neg"),("late_t","late_positive","pos")):
        v[name]=v[numer]/v[denom] if v[denom] else None
    v["p95lo"],v["p95hi"]=np.percentile(values["p95"],[5,95])
    return v


def main():
    freeze=parents()[0]
    cfg=read(freeze)
    with np.load(parent_file(freeze,"service.npz")) as f:
        service={k:f[k] for k in f}
    summary=[];by=[];diff=[];logs=[];trace={}
    with np.load(parent_file(cfg["seq"],"orders.npz")) as seq:
        for j,k in enumerate(STREAMS):
            ix=seq[k]
            d={name:v[ix] for name,v in service.items()}
            jitter=np.random.default_rng(SEED+j).random(ix.shape)
            for gap in (14.,12.,16.):
                for limit in (50.,25.):
                    expired()
                    results={}
                    meta=dict(stream=k,gap=gap,deadline=limit)
                    detailed=gap==14.
                    for arm,*run in outputs(d,gap,limit,jitter):
                        key=dict(**meta,arm=arm)
                        use=np.ones_like(ix,bool)
                        values=measures(*run,d,limit,use)
                        summary.append(dict(**key,**report(values)))
                        for r in range(len(ix)):
                            logs.append(dict(**key,rep=r,**{x:v[r] for x,v in values.items()}))
                        results[arm]=values
                        if detailed:
                            for p,product in enumerate(P):
                                part=measures(*run,d,limit,d["product"]==p)
                                by.append(dict(**key,product=product,**report(part)))
                        if detailed and arm=="feedback":
                            for name,v in zip(("ms","call","skip","report","wait","response"),run,strict=True):
                                trace[k+"."+str(int(limit))+"."+name]=v
                    for arm,v in results.items():
                        row=dict(**meta,ref=arm)
                        for name in ("on_time","tiny_hit","fp","paid","p95","mean","late","late_positive","late_normal"):
                            delta=results["feedback"][name]-v[name]
                            row[name]=delta.mean()
                            row[name+"_lo"],row[name+"_hi"]=np.percentile(delta,[5,95])
                        diff.append(row)
            print(k,len(summary),flush=True)
    for name,items in (("summary",summary),("paired",diff),("by",by),("rep",logs)):
        table(name+".csv",items)
    np.savez_compressed(OUT/"trace.npz",**trace)
    save("summary.json",dict(source=freeze,arms=ARMS,n=len(summary),reps=len(logs),seed=SEED))

if __name__=="__main__":
    main()
