"""DINO33c. Same-pool same-count randomized upgrade control, conditional and integrated."""
import csv
from math import comb
from functools import lru_cache
from collections import defaultdict
import numpy as np
from common import expired,save,parent_file
from scorecard import parents,table,read
from validationcost.project import P,BLOCKS,HIGH,flags,outcome
from validationcost.compare import donor,total
from validationcost.law import plans,ranklaw

@lru_cache(None)
def random_net(n,k,up,down):
    # Condition on the number of promoted early positives, including false positives.
    z=n-up-down
    assert z>=0 and 0<=k<=n
    law=defaultdict(int)
    for i in range(min(k,up)+1):
        for j in range(min(k-i,down)+1):
            law[i-j]+=comb(up,i)*comb(down,j)*comb(z,k-i-j)
    assert sum(law.values())==comb(n,k)
    return {i:v/comb(n,k) for i,v in law.items() if v}

def rank(distance,k):
    if not k: return np.zeros(len(distance))
    t=np.sort(distance)[-k]
    take=(distance>t).astype(float)
    take[distance==t]=(k-take.sum())/(distance==t).sum()
    assert abs(take.sum()-k)<1.e-11
    return take

def run(d,high,n,r,mask,base,quota):
    arm=f"d{high}."
    t,w=ranklaw(donor(d,arm+base,mask,n),n or 1,r)
    flag,need,early,_=flags(d,arm+base,t[:,None])
    idx=d["tiny"]
    dist=d["distance"]
    loc=d["s280area" if base=="need" else "mixarea"]
    hi=d[f"d{high}area"]
    change=np.zeros((len(idx),4))
    change[idx]=np.column_stack([hi[:,1]>=.5,hi[:,1],hi[:,0]>=.5,hi[:,1]>0]).astype(float)-np.column_stack(
        [loc[:,1]>=.5,loc[:,1],loc[:,0]>=.5,loc[:,1]>0]).astype(float)
    cbase=outcome(d,arm+base,t[:,None])[2]
    summary=defaultdict(float)
    signed=defaultdict(float)
    for j in np.flatnonzero(w):
        u=early[j]
        L=int(u.sum())
        gap=dist[u]
        far=(gap>100).astype(float)
        if quota=="wide":
            k=int(far.sum())
            take=far
        else:
            k=L//2
            take=rank(gap,k)
        near=rank(-gap,k)
        match=np.full(L,k/max(1,L))
        assert all(np.isclose(a.sum(),k) for a in (take,near,match))
        delta=change[u]
        plus=delta[:,0]>0
        minus=delta[:,0]<0
        row=dict(needed=need[j].sum(),early=L,extra=k,extra_fp=take@(~d["y"][u]),extra_tiny=take@idx[u],
                 base_half=(cbase[j]>=.5).sum(),all_gain=delta[:,0].sum(),far_gain=far@delta[:,0],
                 near_gain=(1-far)@delta[:,0],up=take@plus,down=take@minus,
                 rr_up=match@plus,rr_down=match@minus,rr_tiny=match@idx[u],rr_fp=match@(~d["y"][u]))
        for label,obs in (("score",take),("random",match),("reverse",near)):
            v=obs@delta
            row[label]=v[0]
            row[label+"_half512"]=v[2]
            row[label+"_cover"]=v[1]/idx.sum()
            row[label+"_joint"]=v[3]
        row["benefit"]=row["score"]-row["random"]
        row["macro"]=row["benefit"]/idx.sum()
        row["net"]=row["score"]/idx.sum()
        if quota=="wide":
            for v,prob in random_net(L,k,int(plus.sum()),int(minus.sum())).items():
                signed[int(row["score"])-v]+=w[j]*prob
        for name,v in row.items():
            summary[name]+=w[j]*v
    if signed:
        bottom=min(signed)
        vec=np.array([signed[k] for k in range(bottom,max(signed)+1)])
        assert abs(vec.sum()-1)<1.e-11
        assert abs(np.arange(bottom,bottom+len(vec))@vec-summary["benefit"])<1.e-11
        return summary,(bottom,vec)
    return summary,None

def main():
    proj,prior=parents()
    assert read(prior)["prior"]==proj
    with parent_file(prior,"by.csv").open() as f:
        lookup={(r["product"],r["block"],r["rule"],r["arm"]):r for r in csv.DictReader(f)}
    by=[];summary=[]
    for k in BLOCKS:
        expired()
        print(k,flush=True)
        data=[]
        for p in P:
            with np.load(parent_file(proj,p+"."+k+".npz")) as a:
                data.append({q:a[q] for q in a.files})
        for rule,mask,n,r in plans(data[0]["rest"]):
            for high in HIGH:
                for base in ("need","mix"):
                    for quota in ("wide","half"):
                        args=dict(block=k,rule=rule,high=high,base=base,quota=quota)
                        items=[];laws=[]
                        for p,d in zip(P,data):
                            obs,w=run(d,high,n,r,mask,base,quota)
                            def ref(mode,m):
                                return float(lookup[p,k,rule,f"d{high}."+mode][m])
                            assert abs(obs["base_half"]-ref(base,"half"))<1.e-11
                            assert abs(obs["base_half"]+obs["all_gain"]-ref("positive","half"))<1.e-11
                            if quota=="wide":
                                assert abs(obs["needed"]+obs["extra"]-ref("wide","calls"))<1.e-11
                                if base=="need":
                                    assert abs(obs["base_half"]+obs["score"]-ref("wide","half"))<1.e-11
                                laws.append(w)
                            items.append(obs)
                            by.append(dict(**args,product=p,**obs))
                        stats={name:(np.mean if name.endswith("cover") or name in ("macro","net") else np.sum)(
                                      [r[name] for r in items]) for name in items[0]}
                        for name in ("macro","net"):
                            a=np.array([r[name] for r in items])
                            stats[name+"_min5"]=(a.sum()-a.max())/5
                            stats[name+"_max5"]=(a.sum()-a.min())/5
                            stats[name+"_plus"]=(a>1.e-11).sum()
                        if laws:
                            stats.update(total(laws))
                        summary.append(dict(**args,**stats))
    table("quota.csv",summary);table("quota_by.csv",by)
    save("summary.json",dict(projection=proj,prior=prior,rows=len(summary),cache=str(random_net.cache_info()),
         half="ex post floor(L/2) highest and lowest distance with uniform cutoff ties",
         random="draw k of L early positives uniformly within each product and threshold. Wide gives exact differences against the draw."))
if __name__=="__main__":
    main()
