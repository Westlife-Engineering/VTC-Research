"""DINO21e. A fixed low-resolution rank permission survives a replacement alarm cut."""
from math import comb
import numpy as np
from common import OUT,EXPAND,expired,parent_file,save
from evidence.verify import groups
from stability.repeat import original
from scorecard import parents,read,metric,dump_metrics,table
from loadbound.design import TAIL,FIRST,VIEWS,units,values,needed,bound
from loadbound.observed import P,labels,load,rank,shuffle
from loadbound.repeat import LABELS,NMC,dist,METRICS

KS = (2,5,8)
ARMS = tuple((arm,k) for arm in TAIL for k in KS)
FIELDS = ("micro","fp","tp","calls","m14","normal","rate","over5","grant","open","over_open","cross","called_micro",
          "perm_micro","perm_fp","qualified","fraction","eligible_calls")


def study(raw,order,g,trace=None):
    """For fixed order, rows with index <16 are available to the rule, others only audited."""
    n = len(order)
    half = np.split(order,2,axis=1)
    batch = np.broadcast_to(raw,(n,*raw.shape))
    where = np.arange(32,raw.shape[-1])
    result = []
    for j,fit in enumerate(half):
        if trace is not None and j:
            break
        cal = np.array(half[1-j],copy=False)
        first = raw[0,fit]
        norm = units(raw[:,fit].swapaxes(0,1))
        u = (batch-norm[0])/norm[1]
        x = u[:,0]
        top = np.sort(first,axis=1)[:,::-1]
        cells = []
        for arm,k in ARMS:
            q = top[:,k-1:k]
            permit = batch[:,0]>q
            assert (np.take_along_axis(permit,fit,axis=1).sum(1)<k).all()
            width = 1.5*permit
            y = u[:,TAIL[arm]].mean(1)
            z = bound(x,y,width,width)
            m14 = rank(z,g)
            other = np.take_along_axis(permit,cal,axis=1).sum(1)
            slice_results = []
            for i,cut in enumerate(half):
                if trace is not None and i:
                    break
                t = np.take_along_axis(z,cut,axis=1).max(1,keepdims=True)
                call = needed(x,t,width,width)
                flag = np.where(call,(x+y)/2,x)>t
                assert np.array_equal(flag,z>t) and np.all(~call|permit)
                f = call[:,where].mean(1)
                opened = np.take_along_axis(call,cal,axis=1).sum(1)
                assert np.all(opened<=other)
                pre = x>t
                def count(a,key):
                    return a[:,g[key]].sum(1)
                def chance(key):
                    return count(pre,key)*(1-f)+count(flag,key)*f
                rate = count(call,"neg")/len(g["neg"])
                tallies = (count(flag,"micro"),count(flag,"neg"),count(flag,"pos"),call[:,where].sum(1),m14,
                           count(call,"neg"),rate,rate>5/16,other,opened,opened>5,
                           count(call^permit,"neg"),count(flag&call,"micro"),chance("micro"),chance("neg"),
                           count(permit,"neg"),count(permit,"neg")/len(g["neg"]),permit[:,where].sum(1))
                slice_results.append(np.stack(tallies))
                if trace is not None:
                    tr = dict(score=z[0],first=x[0],flag=flag[0],call=call[0],elig=permit[0],cut=t[0,0],q=q[0,0])
                    trace[arm,k] = tr
            cells.append(np.stack(slice_results))
        result.append(np.stack(cells))
    return np.concatenate(result,axis=1)


def actual(base,quality,p):
    ids,raw,g,reference = load(base,quality,p)
    # Dummy second half, exact copy for this observed calculation. Never used in fitting.
    data = np.concatenate([raw[:,:16],raw],axis=1)
    assert np.array_equal(data[:,:16],raw[:,:16]) and np.array_equal(data[:,16:],raw)
    outputs = {}
    g2 = {k:v+16 for k,v in g.items()}
    v = study(data,np.arange(32)[None],g2,outputs)
    states = {}
    products = []
    for i,(arm,k) in enumerate(ARMS):
        tr = outputs[arm,k]
        a = tr["call"][16:]
        b = tr["flag"][16:]
        x = tr["first"][16:]
        z = tr["score"][16:]
        e = tr["elig"][16:]
        assert np.array_equal(a,tr["call"][np.r_[0:16,32:len(tr["call"])]])
        method = arm+".k"+str(k)
        hit = np.where(a[g["micro"]],reference[VIEWS[arm]]["pos_hits"],reference[FIRST]["pos_hits"])
        all_hit = np.asarray(reference[VIEWS[arm]]["pos_hits"])
        d = dict(zip(FIELDS,v[i,0,:,0],strict=True))
        for key in ("grant","open","over_open","called_micro","perm_micro","perm_fp","cross"):
            del d[key]
        products.append(dict(product=p,arm=method,q=tr["q"],cut=tr["cut"],fit=a[:16].sum(),n=len(ids)-16,
            n_micro=len(g["micro"]),n_neg=len(g["neg"]),hit=hit.sum(),joint=(hit&b[g["micro"]]).sum(),
            full_hit=all_hit.sum(),full_joint=(all_hit&b[g["micro"]]).sum(),
            **d,**shuffle(x,z,tr["cut"],a,g)))
        states[method] = dict(q=float(tr["q"]),t=float(tr["cut"]),score=z.tolist(),
            call=np.flatnonzero(a).tolist(),permit=np.flatnonzero(e).tolist(),flag=np.flatnonzero(b).tolist())
    save(p+".json",dict(ids=ids,states=states))
    return products


def draws(base,split,p):
    rows,h,g,refs = groups(p)
    train2 = original(p)
    ids = [r["id"] for r in rows+h+train2]
    assert ids==read(base,p+".json")["ids"]
    assert all(r["official_pool"]=="train" and not r["label"] for r in rows[:16]+train2)
    with np.load(parent_file(base,p+".npz"),allow_pickle=False) as f:
        data = f["raw"][:,np.r_[0:16,len(ids)-16:len(ids),16:len(rows)]]
    with np.load(parent_file(split,p+".npz"),allow_pickle=False) as f:
        order = f["order"].astype(int)
    assert order.shape==(NMC,32) and np.all(np.sort(order,axis=1)==np.arange(32))
    g = labels(g,16)
    blocks = []
    for i in range(0,NMC,512):
        expired()
        blocks.append(study(data,order[i:i+512],g))
    v = np.concatenate(blocks,axis=-1)
    assert np.isfinite(v).all()
    np.savez_compressed(OUT/(p+".npz"),draws=v)
    # Exact finite-pool cross-check: condition on each of 32 items being
    # withheld. At most k-1 scores >= its score may enter the training 16.
    a = data[0,:32]
    high = (a[None,:]>=a[:,None]).sum(1)-1
    checks = []
    for k in KS:
        exact = sum(sum(comb(int(num),r)*comb(31-int(num),16-r) for r in range(k))
                    for num in high)/(32*comb(31,16))
        mc = v[ARMS.index(("far",k)),0,FIELDS.index("grant")].mean()/16
        assert exact<=k/17+1.e-12 and abs(exact-mc)<.007
        checks.append(dict(product=p,k=k,unique=len(np.unique(a)),theory=k/17,exact=exact,mc=mc))
    return v,checks


def aggregate(products):
    rows = []
    for arm,k in ARMS:
        name = arm+".k"+str(k)
        records = [q for q in products if q["arm"]==name]
        assert len(records)==6
        entry = dict(arm=name,max_rate=max(r["rate"] for r in records),max_eligible=max(r["fraction"] for r in records))
        for key in records[0]:
            if key in ("arm","q","cut","product"):
                continue
            op = np.mean if key in ("m14","rate","fraction") else np.sum
            entry[key] = op([q[key] for q in records])
        rows.append(entry)
    return rows


def main():
    base,obs,replay,split = parents()[:4]
    quality = read(obs)["quality"]
    assert read(replay)["split"]==split and read(replay)["observed"]==obs and read(split)["source"]==base
    products = [r for p in P for r in actual(base,quality,p)]
    macro = aggregate(products)
    for r in macro:
        print(r["arm"],*(round(r[k],4) for k in ("micro","fp","calls","normal","m14","max_rate")),flush=True)
    table("products.csv",products)
    table("macro.csv",macro)
    config = read(replay)
    sources = {}
    agg = []
    checks = []
    for p in EXPAND:
        val,q = draws(base,split,p)
        checks.extend(q)
        with np.load(parent_file(replay,p+".npz"),allow_pickle=False) as f:
            old = f["draws"]
        sources[p] = (val,old)
        print(p,flush=True)
    def combine(data,names,maximum,means):
        merged = sum(data)
        for i,key in enumerate(names):
            if key in maximum:
                merged[:,:,i] = np.maximum.reduce([d[:,:,i] for d in data])
            if key in means:
                merged[:,:,i] /= len(data)
        return merged
    high = ("over5","over_open","open","grant","rate","fraction")
    sources["P1"] = (combine([d for d,_ in sources.values()],FIELDS,high,("m14",)),
                     combine([d for _,d in sources.values()],METRICS,config["maxima"],config["means"]))
    pairs = []
    for scope,(v,prev) in sources.items():
        for i,(arm,k) in enumerate(ARMS):
            method = arm+".k"+str(k)
            other = prev[config["arms"].index(arm+".sym5")]
            for j,label in enumerate(LABELS):
                for h,f in enumerate(FIELDS):
                    cell = v[i,j,h]
                    agg.append(dict(scope=scope,arm=method,pool=label,metric=f,**dist(cell),mad=abs(cell-v[i,0,h]).mean()))
                    if f in METRICS:
                        delta = cell-other[j,METRICS.index(f)]
                        pairs.append(dict(scope=scope,arm=method,base=arm+".sym5",pool=label,metric=f,**dist(delta),
                            more=(delta>1.e-12).mean(),less=(delta< -1.e-12).mean()))
    table("spread.csv",agg)
    table("paired.csv",pairs)
    table("exact.csv",checks)
    dump_metrics([metric("DINO21e","six-dev",r["arm"],"max_rate",r["max_rate"],"fraction","macro.csv") for r in macro])
    save("summary.json",dict(source=base,quality=quality,obs=obs,prior=replay,split=split,k=KS,arms=ARMS,labels=LABELS,
        fields=FIELDS,maxima=high,means=["m14"],rest="sum",replicates=NMC,
        definition="Strictly exceed kth-largest raw low score among 16 normals before allowing a correction. Other examples use the first score.",
        condition="Rank bound is marginal under normal exchangeability and fixed low function. No conditional or stationarity assumption is asserted.",
        fields_note="grant/open count permitted/called on pool opposite moments. Only held apart from cut in AA/BB. called_micro in draws counts alerted tiny upgrades, not spatial; products.csv hit denotes spatial."))
if __name__=="__main__":
    main()
