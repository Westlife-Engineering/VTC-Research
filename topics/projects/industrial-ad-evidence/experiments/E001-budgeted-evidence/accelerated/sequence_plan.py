"""T4k controller preflight and independent archive alignment."""
from types import SimpleNamespace
import numpy as np
import torch
from common import parent_file,save
from scorecard import parents,read
from vision.analyze import reduce
from accelerated.binary import key
from accelerated.sequence import ARMS,DEPTHS,Staged,cuts,shuffle
from accelerated.sequence_run import allocation
from accelerated.verify import PRODUCT_ORDER,dev


def replay(arm,z):
    if not arm.guards:
        return sum(z)/len(z)
    k=len(z)
    last=k==len(arm.levels)
    r=.5*(z[-2]+z[-1]) if last else z[-1]
    for i in range(k-2,-1,-1):
        radius=arm.guards[i][1]
        r=float(np.clip(r,z[i]-radius,z[i]+radius))
    return r


def oracle(p,u22,m06,extra):
    s=read(u22,p+".json")
    m=read(m06,p+".json")
    new=read(extra,p+".json")
    rows=dev(p)
    ids=s["ids"]
    assert m["ids"]==ids and new["ids"]==ids[:16]+[r["id"] for r in rows]
    ix=[ids.index(q["id"]) for q in rows]
    assert sorted(ix)==list(range(16,len(rows)+16))
    maps=np.load(parent_file(extra,p+".npy"),allow_pickle=False)
    raw=reduce(maps,2)
    assert raw.tolist()==new["raw"] and ((raw-raw[:16].mean())/raw[:16].std()).tolist()==new["z"]
    plan=s["plans"]["7B"]
    keep=list(range(16))+ix
    z={d:[m["scores"]["b"+str(d)][i] for i in keep] for d in DEPTHS if d not in (8,14)}
    z[8]=[plan["only8"]["scores"][i] for i in keep]
    z[14]=new["z"]
    fit={key(k):v[:16] for k,v in z.items()}
    ts=cuts(fit)
    forced=allocation(u22,p,len(rows))
    targets={}
    for name,arm in ARMS.items():
        root=name.split(".")[0]
        t=ts[name]
        target=plan.get(root)
        if target is not None:
            assert t==target["cut"]
        if root in m["scores"]:
            assert t==max(m["scores"][root][:16])
        if arm.kind=="shuffle":
            assert forced[name]==shuffle(p,[target["depth"][i] for i in ix])
        predictions=[]
        for j,i in enumerate(keep):
            values=tuple(z[d][j] for d in arm.levels)
            score=replay(arm,values)
            assert score==arm.combine(values)
            if target is not None:
                assert score==target["scores"][i]
            if root in m["scores"]:
                assert score==m["scores"][root][i]
            if j<16:
                continue
            depth=arm.levels[-1]
            stop=None
            if arm.kind=="need":
                depth=target["depth"][i]
                assert depth==arm.depth(values,t) and arm.levels.index(depth)+1==target["reads"][i]
            if arm.kind=="shuffle":
                depth=stop=forced[name][j-16]
            observed=values[:arm.levels.index(depth)+1]
            decision=(replay(arm,observed)>t) if stop is not None else (score>t)
            assert decision==arm.score(observed,t)
            predictions.append((decision,depth,observed,stop))
        targets[name]=predictions
    return dict(rows=rows,train=ids[:16],ref=new["refs"],fit=fit,cut=ts,targets=targets,forced=forced,raw14=new["raw"])


def check(p,u22,m06,extra):
    plan=oracle(p,u22,m06,extra)
    runner=Staged(SimpleNamespace(cut=plan["cut"],norm={k:(0.,1.) for k in plan["fit"]}),None)
    count=0
    for name,arm in ARMS.items():
        for alert,depth,z,forced in plan["targets"][name]:
            observed=[]
            def submit(image,k,striped,prior=None,x=None):
                assert prior==x==(observed[-1] if observed else None)
                assert k==key(arm.levels[len(observed)])
                value=z[len(observed)]
                observed.append(k)
                return SimpleNamespace(hidden=k,top=torch.tensor(value,dtype=torch.double))
            runner.submit=submit
            assert runner.score(None,arm,forced)==(alert,depth,z,z)
            count+=1
    return count


if __name__=="__main__":
    u22,m06,extra,*prior=parents()
    n=sum(check(p,u22,m06,extra) for p in PRODUCT_ORDER)
    assert n==506*28
    save("summary.json",dict(u22=u22,m06=m06,extra=extra,total=n,arms=list(ARMS),timing=False))
