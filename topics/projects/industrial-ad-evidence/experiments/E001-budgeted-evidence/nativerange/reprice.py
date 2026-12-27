"""D53d. Price the new service block before loading quality for these weights."""
import numpy as np
from common import read_jsonl,parent_file,save
from accelerated.verify import exclusive
from frontier.mixture import mixture_nearest,quantile
from nativerange.dense import TARGET
from nativerange.interleave import MENU,NEW,OLD
from scorecard import read,parents,table


def choose(draw,which):
    names=[r.name for r in MENU]
    t=names.index(TARGET.name)
    cols={"both":[0,1],"forward":[0],"reverse":[1]}[which]
    ms=draw[:,:,cols].mean((1,2))
    old=names.index(OLD)
    new=names.index(NEW.name)
    best=old if ms[old]<=ms[new] else new
    adj=np.array([i for i in range(len(names)) if i not in (old,new,t)]+[best])
    k=adj[np.argmin(abs(ms[adj]-ms[t]))]
    mix=mixture_nearest(ms[adj],ms[t])
    plans={key:x for key,x in zip(names,np.eye(len(names)),strict=True)}
    plans["nearest"]=np.eye(len(names))[k]
    if mix is not None:
        plans["mix"]=np.zeros(len(names))
        plans["mix"][adj]=mix
    out=[]
    for name,u in plans.items():
        w=np.broadcast_to(u[:,None,None]/(2*draw.shape[1]),draw.shape)
        out.append(dict(selector=which,name=name,best700=names[best],select_ms=ms@u,
                        target=ms[t],mean_ms=(draw*w).sum(),p95_ms=quantile(draw.ravel(),w.ravel()),
                        over15=((draw>15)*w).sum(),forward=draw[:,:,0].mean(1)@u,reverse=draw[:,:,1].mean(1)@u,
                        arms="|".join(k for k,v in zip(names,u) if v),weights="|".join(str(v) for v in u if v)))
    return out,{k:v.tolist() for k,v in plans.items()}


def main():
    live=parents()[0]
    uuid,n=exclusive(live)
    info=read(live)
    assert info["keys"]==[r.name for r in MENU]
    keys=info["keys"]
    events=read_jsonl(parent_file(live,"latency.jsonl"))
    assert len(events)==len(keys)*1072
    values={}
    ids=None
    for k in keys:
        pairs=[]
        for phase in ("forward","reverse"):
            obs=sorted((v["id"],v["ms"]) for v in events if v["arm"]==k and v["phase"]==phase)
            seen=[q for q,x in obs]
            ids=seen if ids is None else ids
            assert ids==seen and len(seen)==len(set(seen))==506
            pairs.append([x for q,x in obs])
        values[k]=np.stack(pairs,1)
    draw=np.stack(list(values.values()))
    output=[];plans={}
    for phase in ("both","forward","reverse"):
        rows,plans[phase]=choose(draw,phase)
        output.extend(rows)
    table("tiles.csv",output)
    save("summary.json",dict(source=live,uuid=uuid,observed=n,plans=plans,keys=keys,target=TARGET.name))

if __name__=="__main__":
    main()
