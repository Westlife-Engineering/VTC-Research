"""D49b. No per-product timing, target queries, labels or benchmark scores."""
import numpy as np
from common import OUT,save,parent_file,sha
from scorecard import read,parents,table


def array_space(n,k):
    return np.indices((k,)*n,dtype=np.int8).reshape(n,-1).T


def shortlist(candidates,measures):
    ok=candidates
    for x in measures:
        v=x[ok]
        ok=ok[v==v.max()]
        if len(ok)==1:
            break
    return int(ok[0])


def fields(z):
    clean,sim,ratio,cut=[z[k] for k in ("normal","edits","ratio","cut")]
    neutral=clean<=cut[:,:,None]
    plus=sim>cut[:,:,None,None]
    effective=plus&neutral[:,:,:,None]
    return dict(primary=effective&(ratio>=.5),joint=effective*ratio,pure=ratio>=.5,coverage=ratio,
        alert=effective,no_guard=plus&(ratio>=.5),cutwise=plus,delta=sim-clean[:,:,:,None])


def criteria(z,tags):
    obs=fields(z)
    values={k:v.mean((2,3)) for k,v in obs.items()}
    values["location"]=-z["error"].mean(2)
    for label,a in (("cv",z["normal"]),("cv16",z["fit"])):
        values[label]=-np.log(a.std(2)/a.mean(2))
    values["fpr"]=(z["normal"]>z["cut"][:,:,None]).mean(2)
    subsets={}
    for key in ("busy","quiet","line","spot","12","36"):
        subsets[key]=np.broadcast_to(np.array([key in s.split(".") for s in tags]),(6,56,8))
    for key,ids in (("first",np.arange(56)<28),("even",np.arange(56)%2==0)):
        alt="last" if key=="first" else "odd"
        subsets[key]=np.broadcast_to(ids[None,:,None],(6,56,8))
        subsets[alt]=~subsets[key]
    for key,m in subsets.items():
        for name in ("primary","joint","pure"):
            values[key+"."+name]=(obs[name]*m[:,None]).sum((2,3))/m.sum((1,2))[:,None]
    return values


def select(values,keys,price):
    low=next(i for i,key in enumerate(keys) if ".n98." in key)
    high=next(i for i,key in enumerate(keys) if ".n392.phase." in key and ".l3-12." in key)
    arms={}
    def order(primary):
        variant=primary[:-7] if primary.endswith(".primary") else ""
        return (primary,variant+"joint",variant+"pure")
    def rank(primary):
        terms=order(primary)
        diff=[values[t][:,high]-values[t][:,low] for t in terms]
        return np.lexsort((np.arange(6),*[-v for v in diff[::-1]]))
    for tag in values:
        if "." in tag and not tag.endswith(".primary"):
            continue
        if tag=="fpr":
            continue
        pre=tag.split(".")[0]
        idx=rank(tag)
        a=np.full(6,low)
        a[idx[:3]]=high
        arms["quota."+pre]=a
        if tag=="primary":
            arms["quota.reverse"]=low+high-a
    space=array_space(6,len(keys))
    assert len(space)==10**6
    ix=np.arange(6)
    cost=price[space,0].mean(1)
    tail=price[space,1].mean(1)
    fpr=values["fpr"][ix,space].mean(1)
    cap=cost<=13.8
    risk=tail<=.05
    supply=fpr<=1/16
    pooled=(space==space[:,:1]).all(1)
    feasible={}
    for name,mask,limit in (("all",cap&risk,True),("price",cap&risk,False),
                            ("mean",cap,False),("common",cap&risk&pooled,True)):
        ok=mask.copy()
        if limit:
            ok&=supply
        feasible[name]=int(ok.sum())
        if not ok.any():
            ok=mask&(fpr==fpr[mask].min())
        assert ok.any()
        accepted=np.flatnonzero(ok)
        for key in (["primary","pure","coverage","alert","no_guard","cv","location","joint"]
                    if name=="all" else ["primary"]):
            profit=[values[v][ix,space].sum(1) for v in order(key)]
            # Earlier columns resolve all value ties. Integer arm order is fixed by D37.
            winner=shortlist(accepted,profit)
            arms["menu."+name+"."+key]=space[winner]
    return arms,feasible


def main():
    summary,cost=parents()[:2]
    info=read(summary,"schema.json")
    keys=info["names"]
    price=read(cost,"prices.json")
    assert set(price)==set(keys) and len(keys)==10
    quote=np.array([price[k] for k in keys])
    with np.load(parent_file(summary,"normal.npz")) as f:
        values=criteria(f,info["probes"])
        areas=f["pixels"]
        sign=f["sign"]
    arms,counts=select(values,keys,quote)
    plans={k:v.tolist() for k,v in arms.items()}
    save("choices.json",dict(slots=info["slots"],arms=keys,plans=plans))
    detail=[];rows=[]
    for name,vec in arms.items():
        ix=np.arange(6),vec
        rows.append(dict(plan=name,mean=quote[vec,0].mean(),excess=quote[vec,1].mean(),
                         **{key:v[ix].mean() for key,v in values.items() if "." not in key}))
    for i in range(6):
        for j,key in enumerate(keys):
            detail.append(dict(slot=i,arm=key,pixels=areas[i].mean(),lighten=sign[i].mean(),
                          **{name:v[i,j] for name,v in values.items()}))
    table("proxy.csv",detail)
    table("quotes.csv",rows)
    save("summary.json",dict(projection=summary,cost=cost,grid=counts,plans=len(plans),
         digest=sha((OUT/"choices.json").read_bytes()),limit=[13.8,15.8,.05,.0625]))


if __name__=="__main__":
    main()
