"""D49c. Join locked normal-only portfolios to D37h measured events after selection."""
from itertools import permutations
import numpy as np
from common import save,expired,sha,parent_file
from contrast.score import P
from frontier.mixture import mass,quantile
from prodmapping.decide import array_space,select,criteria
from prodmapping.summary import token
from productmix.upper import load_csv
from reexpand.menu import Card
from reexpand.router import STATIC,LOW,HIGH
from scorecard import parents,read,table

KEYS=list(STATIC)+["main","shuffled","rare","reverse"]
MAIN=KEYS.index("main")
CHECK=("tp","fp","micro","half2048","joint2048","capture2048")


def audit(job,plan):
    cfg=read(plan)
    schemes=read(plan,"choices.json")
    assert sha(parent_file(plan,"choices.json").read_bytes())==cfg["digest"]
    names=schemes["arms"]
    assert names==list(STATIC)
    pos=[schemes["slots"].index(token(p)) for p in P]
    locked={k:np.array(v)[pos] for k,v in schemes["plans"].items()}
    info=read(cfg["projection"])
    assert read(cfg["cost"])["source"]==job
    price=read(cfg["cost"],"prices.json")
    q=np.array([price[k] for k in names])
    probes=read(cfg["projection"],"schema.json")["probes"]
    with np.load(parent_file(cfg["projection"],"normal.npz")) as f:
        t=f["fit"]
        again,grid=select(criteria(f,probes),names,q)
        assert all(np.array_equal(again[k][pos],v) for k,v in locked.items()) and grid==cfg["grid"]
    run=read(job)["source"]
    for origin in info["jobs"]:
        assert read(origin)["fit"]==read(run)["fit"]
        for p in read(origin)["products"]:
            slot=schemes["slots"].index(token(p))
            metadata=read(run,p+".json")
            train=read(origin,p+".json")
            assert train["refs"]==metadata["refs"] and train["fit"]==metadata["train"]
            assert not set(train["normal"])&set(metadata["ids"]+metadata["train"]+metadata["refs"])
            for j,key in enumerate(names):
                np.testing.assert_array_equal(t[slot,j],metadata["setup"][key])
    return locked


def observed(job):
    logs={k:[] for k in KEYS}
    for r in load_csv(job,"all"):
        if r["arm"] in logs:
            logs[r["arm"]].append(r)
    ids=[r["id"] for r in logs["main"]]
    assert len(ids)==len(set(ids))==506
    assert all([r["id"] for r in logs[k]]==ids for k in KEYS)
    by={(r["product"],r["arm"]):r for r in load_csv(job,"by")}
    macro={r["arm"]:r for r in load_csv(job,"macro")}
    card=Card(job,"main",logs,by,macro)
    items=card.items
    membership=np.array([P.index(r["product"]) for r in items])
    tiny=np.array([int(r["tiny"]) for r in items],bool)
    y=np.array([int(r["positive"]) for r in items],bool)
    ix=np.arange(len(y))
    assert (tiny.sum(),y.sum())==(213,275)
    def values(name):
        return np.array([[float(r[name] or 0) for r in logs[k]] for k in KEYS])
    flag=values("alert").astype(bool)
    cover=values("cover2048")*tiny
    data=dict(tp=y&flag,fp=(~y)&flag,micro=tiny&flag,half2048=cover>=.5,joint2048=cover>0,capture2048=cover/213)
    draws=np.stack([values(a) for a in ("forward","reverse")],axis=2)
    for key,u in data.items():
        np.testing.assert_allclose(u.sum(1),[float(macro[k][key]) for k in KEYS],atol=1.e-10,rtol=0)
    for j in ("main","shuffled"):
        code=values("large")[KEYS.index(j)].astype(bool)
        for u in data.values():
            np.testing.assert_array_equal(u[KEYS.index(j)],u[np.where(code,KEYS.index(HIGH.name),KEYS.index(LOW.name)),ix])
    def evaluate(vec,rate,local=False):
        use=vec[membership]
        times=draws[use,ix]
        weights=card.w.reshape(-1,2)
        out=dict(mean=(times*weights).sum(),p95=quantile(times.ravel(),card.w),
                 over=((times>card.tail)*weights).sum(),budget=card.gold["mean"],tail=card.tail)
        details=[]
        chosen={key:u[use,ix] for key,u in data.items()}
        for key,u in chosen.items():
            out[key]=u.sum()
            if key not in ("tp","capture2048"):
                out[key+"_up"]=(u&~data[key][MAIN]).sum()
                out[key+"_down"]=(~u&data[key][MAIN]).sum()
        out["GGG"]=int(out["mean"]<=out["budget"]+1.e-9 and out["fp"]<=card.gold["fp"] and out["over"]<=.05+1.e-12)
        if local:
            for i,p in enumerate(P):
                subset=membership==i
                row=dict(product=p,arm=KEYS[vec[i]],n=subset.sum(),tiny=tiny[subset].sum(),
                         mean=times.ravel()@card.conditional[i],
                         p95=quantile(times.ravel(),card.conditional[i]),budget=card.times[i,-1],tail=card.local[i])
                for key,u in chosen.items():
                    scale=213/row["tiny"] if key=="capture2048" else 1.
                    row[key]=u[subset].sum()*scale
                    row["target_"+key]=data[key][MAIN,subset].sum()*scale
                row["within"]=int(row["mean"]<=row["budget"]+1.e-9 and row["p95"]<=row["tail"] and row["fp"]<=row["target_fp"])
                details.append(row)
            out["local_ok"]=sum(x["within"] for x in details)
            out["macro_half"]=np.mean([x["half2048"]/x["tiny"] for x in details])
        return out,details
    return card,evaluate


def optimum(card,menu):
    static=array_space(6,len(STATIC))
    ix=np.arange(6)
    masks={}
    for name,lim in (("mean",card.gold["mean"]),("excess",.05),("fp",card.gold["fp"])):
        masks[name]=card.val[name][ix,static].sum(1)<=lim+1.e-10
    expense=masks["mean"]&masks["excess"]
    ok=expense&masks["fp"]
    opt=[]
    for mode,h in (("G-G",expense),("GGG",ok),("PPP",ok.copy())):
        if mode=="PPP":
            for m,b in card.constraints("P","P","P"):
                h&=m[ix,static].sum(1)<=b+1.e-10
        for objective in ("half2048","micro"):
            record=dict(scenario=card.rate,guard=mode,objective=objective,feasible=int(h.sum()))
            if h.any():
                gain=card.val[objective][ix,static].sum(1)
                winner=static[np.argmax(np.where(h,gain,-1))]
                record.update(card.summary(np.eye(10)[winner]),code=code(winner))
                if mode=="GGG":
                    hits=[x for x in menu if x["scenario"]==card.rate and x["model"]==objective and
                          x["target"]=="main" and x["rule"]=="GGG" and x["allocation"]=="product"]
                    record["relaxed"]=float(hits[0][objective])
                    assert record[objective]<=record["relaxed"]+1.e-8
            opt.append(record)
    return opt


def code(vec):
    return "-".join(map(str,vec))


def main():
    plan,menu,job=parents()[:3]
    assert read(menu)["job"]==job
    locked=audit(job,plan)
    card,fn=observed(job)
    variants={**locked,**{k:np.full(6,j) for j,k in enumerate(KEYS)}}
    summary=[];details=[];opt=[];perms=[];expected=[]
    for rate in (None,.01,.05):
        expired()
        card.scenario(rate)
        for name,vec in variants.items():
            row,by=fn(vec,rate,True)
            summary.append(dict(scenario=card.rate,name=name,code=code(vec),**row))
            details.extend(dict(scenario=card.rate,name=name,**r) for r in by)
        for name in ("quota.primary","menu.all.primary","menu.price.primary","menu.mean.primary"):
            current=locked[name]
            orig,_=fn(current,rate)
            table_rows=[]
            for perm in sorted(set(permutations(current))):
                a,_=fn(np.array(perm),rate)
                table_rows.append(a)
                perms.append(dict(scenario=card.rate,name=name,code=code(perm),observed=int(np.array_equal(perm,current)),**a))
            stats=dict(scenario=card.rate,name=name,n=len(table_rows),passing=sum(v["GGG"] for v in table_rows))
            for key in (*CHECK,"mean","p95"):
                v=np.array([r[key] for r in table_rows])
                stats.update({key+"_avg":v.mean(),key+"_min":v.min(),key+"_max":v.max(),
                              key+"_ge":(v>=orig[key]-1.e-10).sum()})
            good=[r["half2048"] for r in table_rows if r["GGG"]]
            stats["best_feasible"]=max(good) if good else ""
            expected.append(stats)
        opt+=optimum(card,load_csv(menu,"upper"))
        print(card.rate,len(perms),flush=True)
    for name,data in dict(summary=summary,details=details,limits=opt,permutations=perms,random=expected).items():
        table(name+".csv",data)
    save("summary.json",dict(source=job,plan=plan,menu=menu,products=P,keys=KEYS,digest=read(plan)["digest"],
         uuid=card.uuid,profiles=["observed","0.01","0.05"],baseline="main",workpieces=506))


if __name__=="__main__":
    main()
