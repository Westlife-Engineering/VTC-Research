"""W12. Cross normal sources independently for scaling and the final strict cutoff."""
import numpy as np
from common import PRODUCTS,EXPAND,expired,parent_file,save,sha
from contrast.score import P,NAMES,load
from decision.sequence import ARMS,BLOCKS,decisions,reference
from scale.score import alerts
from scorecard import dump_metrics,metric,parents,read,roc_weights,table
from stability.repeat import original
from vision.analyze import reduce

ARMS4=("tri12","clip12_100","four_wide","clip16_50")
ALL=ARMS4+("full12_20","full16_23")+tuple(f"only{d}" for d in BLOCKS)
SPECS={k:ARMS[k] if k in ARMS else ((int(k[4:]),)*2,()) for k in ALL}
COHORTS={"P0":PRODUCTS,"P1":EXPAND,"six":P}
CELLS=("TT","TF","FT","FF")
RATE=("m14","roc05","delta_m14","delta_roc05")
COUNTS=("micro","fp","tp","blocks","reads","late")
EXITS=tuple("exit"+str(k) for k in BLOCKS)
PAIRS=(("TT","TF"),("TT","FT"),("TF","FF"),("FT","FF"),("TT","FF"),("TF","FT"))


def control(k):
    return ("full12_20" if k in ARMS4[:2] else "full16_23") if k in ARMS4 else k


def source(run,p):
    config=read(run)
    assert config["blocks"]==list(BLOCKS) and config["model"]=="7B" and config["side"]==392
    prior=config["details"][p]
    name,size,m,rows,_,g,x,_=load(prior["prior"])
    assert (name,size,m)==(p,392,"7B")
    assert prior["ids"]==[v["id"] for v in original(p)] and prior["trainfit"]==[v["id"] for v in rows[:16]]
    y=np.load(parent_file(run,p+".npy"),allow_pickle=False)
    assert sha(y.tobytes())==prior["sha"] and y.shape==(16,len(BLOCKS),196)
    base=read(config["u22"],p+".json")
    n=len(rows)
    assert [v["id"] for v in rows]==base["ids"][:n]
    raw={j:reduce(np.concatenate([x[:n,NAMES.index(f"b{j}")],y[:,i]]),2) for i,j in enumerate(BLOCKS)}
    index={"T":np.arange(16),"F":np.arange(n,n+16)}
    assert all(len(v)==n+16 for v in raw.values())
    return rows,g,raw,index,base["plans"]["7B"]


def scale(raw,idx):
    z={}
    for k,v in raw.items():
        subset=v[idx]
        assert subset.std()>1e-8
        z[k]=(v-subset.mean())/subset.std()
    return z


def aggregate(rows,fields,rates=RATE):
    keys={}
    for r in rows:
        keys.setdefault(tuple(r[k] for k in fields),[]).append(r)
    for name,parts in keys.items():
        assert len(parts)==len(P) and [v["product"] for v in parts]==list(P)
        for label,products in COHORTS.items():
            q=[r for r in parts if r["product"] in products]
            out=dict(cohort=label,**dict(zip(fields,name,strict=True)))
            for k in q[0]:
                if k not in (*fields,"product","cut","peak"):
                    out[k]=np.mean([r[k] for r in q]) if k in rates else sum(r[k] for r in q)
            for k in ("blocks","reads"):
                if k in out and "n" in out:
                    out[k+"_mean"]=out[k]/out["n"]
            yield out


def compute(raw,g,n,index,base):
    dev=np.arange(16,n)
    pos,neg=g["pos"],g["neg"]
    tiny=pos[g["tiny"][pos]]
    assert sorted(np.r_[pos,neg])==dev.tolist()
    outcomes={}
    for first in "TF":
        z=scale(raw,index[first])
        for arm,(pair,guards) in SPECS.items():
            y=reference(z,pair,guards)
            beats=y[tiny,None]>y[neg]
            m14=alerts(beats,14)
            roc05=roc_weights(y,neg)[tiny]
            for last in "TF":
                cell=first+last
                t=max(y[index[last]])
                alarm,depth,reads=decisions(z,t,pair,guards)
                assert np.array_equal(alarm,y>t)
                if cell=="TT" and arm in ARMS:
                    v=base[arm]
                    assert y[:n].tolist()==v["scores"][:n] and t==v["cut"]
                    assert depth[:n].tolist()==v["depth"][:n] and reads[:n].tolist()==v["reads"][:n]
                if arm.startswith("only"):
                    u=raw[pair[0]]
                    assert np.array_equal(alarm,u>u[index[last]].max())
                    assert np.array_equal(beats,u[tiny,None]>u[neg])
                outcomes[arm,cell]=dict(y=y,alarm=alarm,depth=depth,reads=reads,cut=t,peak=y[index[last]].argmax(),
                                        beats=beats,m14=m14,roc05=roc05)
    return outcomes,dict(dev=dev,pos=pos,neg=neg,tiny=tiny)


def flips(a,b,ix):
    dev=ix["dev"]
    out={}
    for label,indices in ix.items():
        x=a["alarm"][indices];y=b["alarm"][indices]
        out[label+"_up"]=int((~x&y).sum())
        out[label+"_down"]=int((x&~y).sum())
    for k in ("depth","reads"):
        out[k+"_later"]=int((b[k][dev]>a[k][dev]).sum())
        out[k+"_earlier"]=int((b[k][dev]<a[k][dev]).sum())
    return out


def outcome(a,b,ix,pair):
    v,p,r,t=(ix[k] for k in ("dev","pos","neg","tiny"))
    d=dict(n=len(v),n_pos=len(p),n_tiny=len(t),n_neg=len(r),cut=a["cut"],peak=a["peak"],
           blocks=int(a["depth"][v].sum()),reads=int(a["reads"][v].sum()),
           normal_blocks=int(a["depth"][r].sum()),normal_reads=int(a["reads"][r].sum()),
           late=int((a["depth"][v]==pair[1]).sum()),
           micro=int(a["alarm"][t].sum()),tp=int(a["alarm"][p].sum()),fp=int(a["alarm"][r].sum()),
           m14=a["m14"].mean(),roc05=a["roc05"].mean(),delta_m14=(a["m14"]-b["m14"]).mean(),
           delta_roc05=(a["roc05"]-b["roc05"]).mean(),
           changed_score=int((a["y"][v]!=b["y"][v]).sum()),**flips(b,a,ix))
    for j in BLOCKS:
        d[f"exit{j}"]=int((a["depth"][v]==j).sum())
    assert sum(d[k] for k in EXITS)==len(v)
    return d


def main():
    run,u22=parents()
    assert read(run)["u22"]==u22
    details=[];switch=[];effects=[]
    for p in P:
        expired()
        rows,g,raw,index,base=source(run,p)
        values,ix=compute(raw,g,len(rows),index,base)
        report={}
        for arm,(pair,steps) in SPECS.items():
            q={}
            for cell in CELLS:
                a=values[arm,cell]
                b=values[control(arm),cell]
                q[cell]=outcome(a,b,ix,pair)
                details.append(dict(product=p,arm=arm,cell=cell,**q[cell]))
                report[arm+"."+cell]={k:a[k][:len(rows)].tolist() for k in ("y","depth","reads","alarm")}
                report[arm+"."+cell]["cut"]=a["cut"]
            for left,right in PAIRS:
                switch.append(dict(product=p,arm=arm,left=left,right=right,
                                   **flips(values[arm,left],values[arm,right],ix)))
            for k in (*COUNTS,*EXITS,*RATE):
                tt,tf,ft,ff=[q[c][k] for c in CELLS]
                change=ff-tt
                scale_eff=.5*(ft-tt+ff-tf)
                cut_eff=.5*(tf-tt+ff-ft)
                assert abs(change-scale_eff-cut_eff)<1e-10
                if k in RATE:
                    assert tf==tt and ff==ft
                if arm.startswith("only"):
                    assert tt==ft and tf==ff
                effects.append(dict(product=p,arm=arm,metric=k,scale_first=ft-tt,scale_last=ff-tf,
                                    threshold_first=tf-tt,threshold_last=ff-ft,
                                    scale=scale_eff,threshold=cut_eff,interaction=ff-ft-tf+tt,delta=change))
        save(p+".json",dict(ids=[r["id"] for r in rows],report=report))
    totals=list(aggregate(details,["arm","cell"]))
    moves=list(aggregate(switch,["arm","left","right"]))
    avg=[]
    for group in (False,True):
        data=[v for v in effects if (v["metric"] in RATE)==group]
        rates=tuple(data[0]) if group else ()
        avg.extend(aggregate(data,["arm","metric"],rates))
    for name,items in [("product",details),("summary",totals),("flips",moves),("switch",switch),("factors",avg),("parts",effects)]:
        table("w12-"+name+".csv",items)
    dump_metrics([metric("W12","six-dev",r["arm"]+"."+r["cell"],"m14",r["m14"],"fraction","w12-summary.csv")
                  for r in totals if r["cohort"]=="six"])
    save("summary.json",dict(w11=run,u22=u22,pools=CELLS,arms=SPECS,n=506,products=P,cohorts=COHORTS,
        checked=len(P)*sum(k in ARMS for k in ALL),pool_key="scale then threshold. T=trainfit. F=original fit."))


if __name__=="__main__":
    main()
