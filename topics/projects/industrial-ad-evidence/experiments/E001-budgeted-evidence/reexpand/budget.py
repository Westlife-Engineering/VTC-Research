"""DINO43c. Freeze a B3 gate after initial exploration, compare fixed and reassigned services."""
from collections import defaultdict
import csv
import numpy as np
from common import OUT,expired,save,parent_file
from contrast.score import P
from reexpand.allocation import gates,signals,margin,options,exact_m,labels
from reexpand.robust import block,chances
from reexpand.cutoffs import reroll
from scale.score import alerts
from scorecard import read,parents,table,metric,dump_metrics

PRIMARY="late.maxHigh.4.margin"
SETTINGS=("late","lateMean","depth","restored","full12","cross11","cross12")
CONTROLS=("maxHigh.4","maxLow.12","maxHigh.1","gapHigh.4","areaLow.4","tailHigh.4","invert")


def policy(fields,dev,ids):
    choices=gates(fields,dev,ids)
    x=fields["max"]
    policies={k:choices["online."+k][0] for k in CONTROLS if k not in ("invert","maxHigh.1")}
    policies["maxHigh.1"]=x>max(x[:16])
    policies["invert"]=~policies["maxHigh.4"]
    return policies


def arrays(a,b,mode):
    x=np.stack((a,b),1)
    if mode=="margin":
        return np.stack([margin(u) for u in (a,b)],1)
    return (x-x[:16].mean(0))/x[:16].std(0)


def compare(rows,g,pair,xy,q,take,mode,m):
    stop=len(rows)
    sel=slice(16,stop)
    pos,tiny=labels(rows[sel])
    picked=take[sel]
    n=len(picked)
    k=int(picked.sum())
    d=int(take[-56:].sum())
    joint=xy[np.arange(len(xy)),take.astype(int)]
    s=joint[sel]
    one=np.stack((~picked,picked),axis=1)
    prior=np.array([1.-k/n,k/n])
    flag=xy[sel]>0 if mode=="margin" else xy[sel]>joint[:16].max()
    true=chances(xy[sel].reshape(-1),joint[-56:],30,2).reshape(n,2)
    strict=chances(xy[sel].reshape(-1),joint[-56:],30,1).reshape(n,2)
    rerouted=reroll(xy[sel],xy[-56:],d,30,2)
    m14=alerts(s[tiny,None]>s[~pos],14)
    wins=joint[g["ix"]]-joint[stop:-56]
    row=dict(n=n,selected=k,selected_pool=d,selected_fit=take[:16].sum(),selected_normal=picked[~pos].sum(),
       selected_tiny=picked[tiny].sum(),selected_positive=picked[pos].sum(),win=(wins>0).sum(),tie=(wins==0).sum(),
       positions=(n-k)*pair[0].depth_cost+k*pair[1].depth_cost,pairs=(n-k)*pair[0].attention_cost+k*pair[1].attention_cost,
       m14=m14.mean(),m14_half=(m14*(one[tiny]*q[tiny,:,1]).sum(1)).mean(),
       m14_cover=(m14*(one[tiny]*q[tiny,:,2]).sum(1)).mean(),random_m14=m[k].sum(1).mean(),
       random_m14_half=(m[k]*q[tiny,:,1]).sum(1).mean(),random_m14_cover=(m[k]*q[tiny,:,2]).sum(1).mean())
    for label,v in (("T",flag*one),("T_random",flag*prior),("R",true*one),("R_random",rerouted*prior),
                    ("R_query",true*prior),("R_pool",rerouted*one),("Rc",strict*one),
                    ("pure",one),("pure_random",prior[None,:]*np.ones_like(true))):
        for target,y in (("micro",tiny[:,None]),("fp",~pos[:,None]),("tp",pos[:,None]),
                         ("half",q[:,:,1]),("cover",q[:,:,2]),("all",q[:,:,3]),("ends",q[:,:,7])):
            if label.startswith("pure") and target in ("fp","tp","micro"):
                continue
            row[label+"_"+target]=(v*y).sum()
    for label in ("R","T","pure"):
        for target in ("half","cover"):
            row[label+"_gain_"+target]=row[label+"_"+target]-row[label+"_random_"+target]
    return row


def extract(fixed,p):
    orig=read(fixed)
    fold=orig["fold"]
    rows,h,g,meta=block(orig["job"],p)
    assert read(fixed,p+".json")==meta
    ids=meta["ids"]+meta["rest"]
    dev=slice(16,len(rows))
    pos,tiny=labels(rows[dev])
    out=[]
    with np.load(parent_file(fixed,p+".npz")) as f:
        fields=signals(f["aligned"])
        choices=policy(fields,dev,ids)
        np.savez_compressed(OUT/(p+".npz"),**choices)
        for label in SETTINGS:
            pair=options()[label]
            a,b=[f[r.name+".s"] for r in pair]
            q=np.stack([f[r.name+".q"][:,1] for r in pair],1)
            for mode in ("margin","z"):
                expired()
                xy=arrays(a,b,mode)
                m=exact_m(len(pos),xy[dev][~pos],xy[dev][tiny])
                for gate,take in choices.items():
                    v=compare(rows,g,pair,xy,q,take,mode,m)
                    out.append(dict(arm=label+"."+gate+"."+mode,product=p,fold=fold,
                                    routes=label,gate=gate,scale=mode,**v))
    print(p,len(out),flush=True)
    return out


def reduce(by):
    data=defaultdict(list)
    for v in by:
        data[v["arm"]].append(v)
    rows=[]
    for name,d in data.items():
        assert [r["product"] for r in d]==list(P)
        out={}
        for key in d[0]:
            a=[r[key] for r in d]
            if key in ("arm","fold","routes","gate","scale"):
                out[key]=a[0]
            elif key!="product":
                out[key]=(np.mean if key.startswith(("m14","random_m14")) else np.sum)(a)
        for label in ("R_gain_half","pure_gain_half","T_gain_half"):
            delta=np.array([v[label] for v in d])
            out[label+"_positive"]=(delta>1.e-9).sum()
            out[label+"_worst5"]=delta.sum()-delta.max()
        for key in ("positions","pairs"):
            out[key]/=out["n"]
        rows.append(out)
    return rows


def regression(prior,macro):
    with parent_file(prior,"online.csv").open() as f:
        old={row["arm"]:row for row in csv.DictReader(f)}
    n=0
    for v in macro:
        if v["scale"]!="margin" or v["gate"] in ("invert","maxHigh.1"):
            continue
        ref=old[v["routes"]+".online."+v["gate"]]
        for key in ("micro","fp","half","cover","tp"):
            assert np.isclose(v["T_"+key],float(ref[key]))
            assert np.isclose(v["T_random_"+key],float(ref["random_"+key]))
        for key in ("m14","m14_half","m14_cover","random_m14","random_m14_half","random_m14_cover","selected"):
            assert np.isclose(v[key],float(ref[key]))
        n+=1
    assert n==5*len(SETTINGS)
    return n


def main():
    fixed,prior=parents()[:2]
    fold=read(fixed)["fold"]
    by=[r for p in P for r in extract(fixed,p)]
    macro=reduce(by)
    n=regression(prior,macro) if fold==0 else 0
    table("by.csv",by)
    table("macro.csv",macro)
    primary=next(v for v in macro if v["arm"]==PRIMARY)
    dump_metrics([metric("DINO43c","six-dev",PRIMARY,key,primary[key],"items","macro.csv")
                  for key in ("T_half","R_half","R_random_half","R_gain_half","R_fp","R_micro")])
    save("summary.json",dict(fixed=fixed,prior=prior,primary=PRIMARY,fold=fold,arms=len(macro),checked=n,
       alternatives={k:[r.name for r in options()[k]] for k in SETTINGS},
       margin="T uses separate T16 max. R pools compare the routed margin above own maximum, scaled by T16 sd.",
       z="T uses maximum of selected z on T16. T_random permutes development conditional on that cut. R reroutes pool.",
       random="Independent within product: choose k of n dev and d of 56 donors before drawing 30 for cutoff.",
       R="Rank two of 30 descending. Rc uses rank one. R_query and R_pool permute only named group.",
       notes="Fold zero explored before gate selection. All folds share dev, and T16 is reused."))


if __name__=="__main__":
    main()
