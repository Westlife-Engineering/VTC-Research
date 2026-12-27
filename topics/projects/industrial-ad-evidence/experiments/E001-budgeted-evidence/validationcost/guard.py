"""DINO33f. Equal-size upgrades after low-peak replacement, inverse geometry."""
import csv
from collections import defaultdict
import numpy as np
from common import expired,save,parent_file
from scorecard import parents,read,table
from validationcost.project import P,HIGH
from validationcost.compare import donor,total
from validationcost.law import ranklaw,plans
from validationcost.quota import random_net

def arms(d,src,high,diam):
    idx=np.arange(len(d["tiny"]))
    axis=(src["dist"]>diam).astype(int)
    z=src["vals"][idx[:,None],np.arange(4),axis,1]
    half=z[:,2,1]-z[:,1,1]
    ends=z[:,2,6]-z[:,1,6]
    assert np.isin(half,(-1,0,1)).all() and np.isin(ends,(-1,0,1)).all()
    return np.stack([half,ends],1)

def simulate(early,w,domain,take,delta,d):
    pool=early&domain
    chosen=pool&take
    L=pool.sum(1)
    k=chosen.sum(1)
    fraction=k/np.maximum(1,L)
    actual=chosen@delta
    random=(pool@delta)*fraction[:,None]
    signed=defaultdict(float)
    for j in np.flatnonzero(w):
        v=delta[pool[j],0]
        for change,mass in random_net(int(L[j]),int(k[j]),int((v>0).sum()),int((v<0).sum())).items():
            signed[int(actual[j,0])-change]+=mass*w[j]
    bottom=min(signed)
    law=(bottom,np.array([signed[v] for v in range(bottom,max(signed)+1)]))
    act=w@actual
    rr=w@random
    return dict(pool=w@L,k=w@k,obs=act[0],random=rr[0],gain=act[0]-rr[0],
        macro=(act[0]-rr[0])/d["tiny"].sum(),ends=act[1],ends_rr=rr[1],ends_adv=act[1]-rr[1],
        all_obs=w@(pool@delta[:,0]),all_ends=w@(pool@delta[:,1])),law

def main():
    proj,prev=parents()
    cfg=read(prev)
    lookup={(read(r)["last"],k):r for r in read(cfg["sources"])["source"] for k in read(r)["blocks"]}
    ref={(r["block"],r["rule"],r["arm"],r["product"]):r
          for r in csv.DictReader(parent_file(prev,"by.csv").open()) if r["shape"]=="inverse"}
    rows=[];by=[]
    for k in cfg["blocks"]:
        expired()
        for h in HIGH:
            stats=defaultdict(list);laws=defaultdict(list)
            for p in P:
                path=p+"."+k+".npz"
                with np.load(parent_file(proj,path)) as f:
                    d={q:f[q] for q in f.files}
                with np.load(parent_file(lookup[h,k],path)) as a:
                    delta=arms(d,a,h,cfg["diameter"])
                    far=a["sep"]>100
                    close=a["gap"]<=1
                for name,mask,n,r in plans(d["rest"]):
                    if name=="R16c": continue
                    t,w=ranklaw(donor(d,"d"+str(h),mask,n),n or 1,r)
                    early=d["s280"][-len(far):]-1.5>t[:,None]
                    for mode,domain,take in (("farWide",True,far),("guardWide",far,close),
                                             ("guardAll",True,far&close)):
                        z,law=simulate(early,w,domain,take,delta,d)
                        arm="guardWide" if mode=="guardAll" else mode
                        def rec(u,m):
                            return float(ref[k,name,f"d{h}."+u,p][m])
                        for a,b in (("obs","half"),("k","calls"),("ends","ends_hit")):
                            assert abs(z[a]-rec(arm,b)+rec("mix",b))<1e-10
                        args=k,h,name,mode
                        stats[args].append(z)
                        laws[args].append(law)
                        by.append(dict(block=k,high=h,rule=name,mode=mode,product=p,**z))
            for arg,values in stats.items():
                z={key:sum(x[key] for x in values) for key in values[0]}
                v=[x["macro"] for x in values]
                z["macro"]=np.mean(v)
                z.update(min5=(sum(v)-max(v))/5,max5=(sum(v)-min(v))/5,better=sum(x>1e-10 for x in v))
                check=total(laws[arg])
                assert abs(check["avg"]-z["gain"])<1e-11
                rows.append(dict(block=k,high=h,rule=arg[2],mode=arg[3],**z,**check))
    table("guard.csv",rows);table("by.csv",by)
    save("summary.json",dict(prior=prev,source=proj,
        note="farWide vs equally many from all early. guardWide vs equally many from far. guardAll vs equally many from all early. Baseline mix for any not selected."))
if __name__=="__main__":
    main()
