"""D53b. Lock a mean-time comparison, without consulting any outcomes."""
import numpy as np
from common import read_jsonl,parent_file,save
from accelerated.verify import exclusive
from frontier.mixture import mixture_nearest,quantile
from nativerange.dense import TARGET,SIZES
from scorecard import read,parents,table


def choose(x,w,keys):
    times=x@w
    control=times[keys.index(TARGET.name)]
    for mode in ("b11","b12","either"):
        sel=np.array([i for i,k in enumerate(keys) if k.split(".")[0] in {"s"+str(s) for s in SIZES}
                      and (mode=="either" or k.endswith(mode))])
        assert len(sel)==(10 if mode=="either" else 5)
        avail=times[sel]
        near=np.argmin(abs(avail-control))
        adj=mixture_nearest(avail,control)
        for how,weights in (("nearest",np.eye(len(sel))[near]),("mix",adj)):
            if weights is not None:
                u=np.zeros(len(keys))
                u[sel]=weights
                yield mode+"."+how,u


def plan(draw,keys,weights,scenario):
    output=[];plans={}
    for phase,x in (("both",draw),("forward",draw[:,:,:1]),("reverse",draw[:,:,1:])):
        cols=x.reshape(len(keys),-1)
        w=np.repeat(weights/x.shape[2],x.shape[2])
        opts=dict(choose(cols,w,keys))
        opts.update({k:np.eye(len(keys))[i] for i,k in enumerate(keys)})
        for name,u in opts.items():
            times=draw@np.ones(2)/2
            mean=(times@weights)@u
            tail=quantile(draw.ravel(),(u[:,None,None]*np.repeat(weights[None,:,None]/2,2,axis=2)).ravel())
            train=(cols@w)@u
            target=(cols@w)[keys.index(TARGET.name)]
            limits=(u[:,None,None]*weights[None,:,None]/2)
            output.append(dict(scenario=scenario,selector=phase,name=name,training_ms=train,training_target=target,
                mean_ms=mean,p95_ms=tail,over15=float(((draw>15)*limits).sum()),
                forward=u@draw[:,:,0]@weights,reverse=u@draw[:,:,1]@weights,
                arms="|".join(k for k,t in zip(keys,u) if t>0),
                weights="|".join(str(t) for t in u if t>0)))
            if phase=="both":
                plans[name]=u.tolist()
    return output,plans


def main():
    live=parents()[0]
    uuid,n=exclusive(live)
    info=read(live)
    assert not info["probe"]
    keys=info["keys"]
    events=read_jsonl(parent_file(live,"latency.jsonl"))
    assert len(events)==len(keys)*1072
    pairs={}
    ids=None
    for k in keys:
        for phase in ("forward","reverse"):
            data=[(r["id"],r["ms"]) for r in events if r["arm"]==k and r["phase"]==phase]
            assert len(data)==len(dict(data))==506
            group=sorted(dict(data))
            ids=group if ids is None else ids
            assert ids==group
            pairs[k,phase]=np.array([d for i,d in sorted(data)])
    draw=np.stack([np.stack([pairs[k,v] for v in ("forward","reverse")],1) for k in keys])
    rows,plans=plan(draw,keys,np.ones(506)/506,"observed")
    table("price.csv",rows)
    save("summary.json",dict(source=live,uuid=uuid,observed=n,plans=plans,keys=keys,target=TARGET.name,
        criterion="T16 same-board mean. Costs only. Forward and reverse choices are separate diagnostics."))

if __name__=="__main__":
    main()
