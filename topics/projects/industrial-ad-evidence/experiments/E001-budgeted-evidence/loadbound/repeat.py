"""DINO21b. Use original DINO14c assignments, never fit on development negatives."""
import numpy as np
from common import OUT,EXPAND,expired,parent_file,save
from evidence.verify import groups
from normalshift.regroup import ARMS,FIELDS,NMC,LABELS,dist
from scorecard import parents,read,metric,dump_metrics,table
from stability.repeat import original
from loadbound.design import TAIL,proposals,evaluate,units
from loadbound.observed import labels,rank

SELECT = ("sym5","sym4","sym6","veto5","sym_08","sym_12","sym_10")
METRICS = ("micro","fp","tp","calls","m14","normal","rate","beyond","opposite","over5","r","fitted","loo","fail")


def sim(data,perm,g):
    out = {}
    rows = np.broadcast_to(data,(len(perm),*data.shape))
    for j,fit in enumerate(np.split(perm,2,axis=1)):
        train = data[:,fit].swapaxes(0,1)
        other = perm[:,16:] if j==0 else perm[:,:16]
        for arm,cols in TAIL.items():
            take = [0,*cols]
            raw = rows[:,take]
            tr = train[:,take]
            for rule,(d,u,ft,lo,bad) in proposals(tr,True):
                if rule not in SELECT and not (arm=="dual" and rule in ("sym8","sym_07")):
                    continue
                label = arm+"."+rule
                if label not in out:
                    out[label] = np.empty((4,len(METRICS),len(perm)))
                for k,indices in enumerate(np.split(perm,2,axis=1)):
                    cut = data[take][:,indices].swapaxes(0,1)
                    x,z,t,use,pred = evaluate(raw,tr,cut,d[:,None],u[:,None])
                    if k==j:
                        assert np.array_equal(np.take_along_axis(use,fit,axis=1).sum(-1),ft)
                        m = rank(z,g)
                    else:
                        m = None
                    nc = use[:,g["neg"]].sum(1)
                    rate = nc/len(g["neg"])
                    count = np.take_along_axis(use,other,axis=1).sum(-1)
                    out[label][j*2+k] = np.stack([pred[:,g["micro"]].sum(1),pred[:,g["neg"]].sum(1),
                        pred[:,g["pos"]].sum(1),use[:,32:].sum(1),m if m is not None else np.zeros(len(perm)),
                        nc,rate,rate>5/16,count,count>5,u,ft,lo,bad])
                out[label][j*2+(1-j),4] = out[label][j*2+j,4]
        for label,i in (("fixed",6),("first",0)):
            if label not in out:
                out[label] = np.zeros((4,len(METRICS),len(perm)))
            mu,sd = units(train[:,i])
            z = (data[i]-mu)/sd
            m = rank(z,g)
            for k,indices in enumerate(np.split(perm,2,axis=1)):
                threshold = np.take_along_axis(z,indices,axis=1).max(1,keepdims=True)
                pred = z>threshold
                out[label][j*2+k,:3] = np.stack([pred[:,g[key]].sum(1) for key in ("micro","neg","pos")])
                out[label][j*2+k,4] = m
    return np.stack(list(out.values())),list(out)


def calculate(p,base,source,split):
    rows,h,g,refs = groups(p)
    fit = original(p)
    ids = [r["id"] for r in rows+h+fit]
    assert all(r["official_pool"]=="train" and not r["label"] for r in rows[:16]+fit)
    for key in ("id","group","file_sha256"):
        assert len({r[key] for r in rows+fit+refs})==len(rows+fit+refs)
    assert read(base,p+".json")["ids"]==ids
    with np.load(parent_file(base,p+".npz"),allow_pickle=False) as f:
        data = f["raw"][:,np.r_[0:16,len(ids)-16:len(ids),16:len(rows)]]
    with np.load(parent_file(split,p+".npz"),allow_pickle=False) as f:
        perm = f["order"].astype(int)
        prev = f["draws"]
    assert perm.shape==(NMC,32) and np.all(np.sort(perm,axis=1)==np.arange(32))
    g = labels(g,16)
    ref = read(source,p+".json")
    assert ids[:len(rows)]==ref["ids"]
    original_fit,arms = sim(data,np.arange(32)[None],g)
    for i,key in enumerate(arms):
        z = ref["states"][key]
        assert original_fit[i,0,3,0]==sum(j>=16 for j in z["call"])
        for k,f in enumerate(("micro","neg","pos")):
            assert original_fit[i,0,k,0]==np.isin(g[f]-16,z["alarm"]).sum()
    arr = []
    for start in range(0,NMC,256):
        expired()
        v,order = sim(data,perm[start:start+256],g)
        assert order==arms
        arr.append(v)
    result = np.concatenate(arr,axis=-1)
    assert np.isfinite(result).all()
    for arm in ("g2","far","first"):
        name = arm if arm=="first" else arm+".sym_12"
        for j,field in enumerate(FIELDS):
            np.testing.assert_allclose(result[arms.index(name),:,METRICS.index(field)],
                    prev[:,list(ARMS).index(arm),j],atol=1.e-12,rtol=0)
    np.savez_compressed(OUT/(p+".npz"),draws=result)
    return result,arms


def metrics(scope,v,arms,out,contrasts,violations):
    for i,arm in enumerate(arms):
        for j,label in enumerate(LABELS):
            for k,f in enumerate(METRICS):
                a = v[i,j,k]
                delta = v[i,0,k]-a
                out.append(dict(scope=scope,arm=arm,pool=label,metric=f,**dist(a),mad=abs(delta).mean(),
                                p_abs95=np.percentile(abs(delta),95)))
            if j in (0,3):
                for name in ("rate","opposite"):
                    a = v[i,j,METRICS.index(name)]
                    scale = 16 if name=="rate" else 1
                    violations.append(dict(scope=scope,arm=arm,pool=label,measure=name,
                        **{f"above{b}":float((a*scale>b).mean()) for b in (4,5,6,8)}))
        if ".sym5" not in arm:
            continue
        prefix = arm.split(".")[0]+"."
        for comp in ("fixed",prefix+"sym_12",prefix+"sym_08",prefix+"sym_10",
                     prefix+("sym_07" if arm.startswith("dual.") else "veto5")):
            difference = v[i]-v[arms.index(comp)]
            for j,label in enumerate(LABELS):
                more = difference[j,0]>0
                nofp = difference[j,1]<=0
                cheaper = difference[j,3]<0
                for k,f in enumerate(METRICS[:7]):
                    delta = difference[j,k]
                    contrasts.append(dict(scope=scope,arm=arm,base=comp,pool=label,metric=f,**dist(delta),
                        more=(delta>1.e-12).mean(),less=(delta< -1.e-12).mean(),
                        more_nofp=(more&nofp).mean(),more_nofp_less_calls=(more&nofp&cheaper).mean(),
                        no_loss_fewer_calls=((difference[j,0]>=0)&nofp&cheaper).mean(),
                        reverse=((delta*difference[0,k]<-1.e-12)).mean()))


def main():
    base,source,split = parents()[:3]
    assert read(split)["source"]==base==read(source)["base"]
    out,comp,viol = [],[],[]
    joint = None
    maxima = ("rate","beyond","opposite","over5")
    means = ("m14","r")
    for p in EXPAND:
        v,arms = calculate(p,base,source,split)
        metrics(p,v,arms,out,comp,viol)
        if joint is None:
            joint = v.copy()
            head = arms
        else:
            assert arms==head
            for k,name in enumerate(METRICS):
                joint[:,:,k] = (np.maximum(joint[:,:,k],v[:,:,k]) if name in maxima else
                                joint[:,:,k]+v[:,:,k])
        print(p,v.shape,flush=True)
    for name in means:
        joint[:,:,METRICS.index(name)] /= len(EXPAND)
    metrics("P1",joint,arms,out,comp,viol)
    table("spread.csv",out)
    table("contrast.csv",comp)
    table("exceed.csv",viol)
    dump_metrics([metric("DINO21b","P1-dev",r["arm"],"worst_rate",r["mean"],"fraction","spread.csv")
                  for r in out if r["scope"]=="P1" and r["pool"]=="AA" and r["metric"]=="rate"])
    save("summary.json",dict(base=base,observed=source,split=split,products=EXPAND,arms=arms,repeats=NMC,
        labels=LABELS,metrics=METRICS,maxima=maxima,means=means,others="sum across products",
        exposure="P1 same-source fit-only reassignments. First letter selects training of moments and both radii, second re-fits the maximum.",
        definitions="rate: dev negative calls divided by dev negatives. opposite: count on 16 normals opposite the fit. Independent of selection only for AA, BB. beyond and over5 at 5/16.",
        control="Same partitions as DINO14c, validated all original fields in far and g2 r1.5 and first, all pools."))
if __name__=="__main__":
    main()
