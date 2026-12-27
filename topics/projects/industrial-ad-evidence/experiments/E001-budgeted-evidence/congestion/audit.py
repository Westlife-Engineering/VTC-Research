"""D32c audit. Separate service estimates, measured decisions, and clocked delivery."""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from common import OUT,expired,parent_file,save,read_jsonl
from scorecard import parents,read,table
from accelerated.verify import exclusive
from flow.simulate import fifo,P
from congestion.schedule import match,eligible,BASE,LOW,causal
from congestion.service import MS,LIMIT,GAP,FIX,TEMPLATE,LIVE
from congestion.replay import measures,report


def hardware(samples,rows):
    wall=rows[0]["wall"]+.002
    end=wall+rows[-1]["end"]*1.e-9
    assert all(r["wall"]==rows[0]["wall"] for r in rows)
    v=np.array([[float(q) for q in z["state"].split(",")[1:]] for z in samples if wall<=z["time"]<=end])
    result=dict(wall_start=wall,wall_end=end,samples=len(v))
    if len(v):
        for col,a in zip(("mem","util","temp","sm","memclk","power"),v.T,strict=True):
            result[col]=np.mean(a)
            result[col+"_min"]=np.min(a)
            result[col+"_max"]=np.max(a)
    return result


def reconstruct(source,freeze,rows,indices):
    samples=read(source,"occupancy.json")["samples"]
    group=defaultdict(list)
    seen={}
    for r in rows:
        key=r["phase"],r["arm"]
        group[key].append(r)
        i=r["i"]
        obs=r["obs"]
        paid=obs["called"]
        task=r["arm"]
        assert r["end"]>r["start"]>=0
        name=FIX if task==FIX else ("noFeedback" if paid else "first")
        assert seen.setdefault((i,name),obs)==obs
        if task==FIX:
            assert not paid and obs["flag"]==freeze[FIX+".flag"][i] and obs["side"]==588
        else:
            need=freeze["required"][i]
            assert obs["required"]==need and (not paid or need)
            assert obs["cut"]==freeze["cut"][i] and obs["head"]==freeze["head"][i]
            assert obs["flag"]==(freeze[BASE+".flag"][i] if paid else freeze["first"][i])
            assert obs["side"]==(784 if paid else 280)
        assert (obs["center"] is not None)==obs["flag"]
    assert len(seen)==2*1012+312
    assert len(group)==3*len(TEMPLATE)+len(indices)*len(LIVE)
    template={};meta=[];results={}
    for (phase,name),events in group.items():
        if phase=="warm":
            assert len(events)==60
            continue
        data=lambda k:np.array([r[k] for r in events])
        pred=np.array([r["obs"]["flag"] for r in events])
        paid=np.array([r["obs"]["called"] for r in events])
        current=phase in indices
        ix=indices[phase] if current else indices["dev_log"]
        np.testing.assert_array_equal(data("i"),ix)
        t=data("start");u=data("end")
        due=np.arange(len(ix))*(GAP if current else 0)*MS
        lag=t-np.maximum(np.r_[0,u[:-1]],due)
        service=(u-t)/MS
        wait=(t-due)/MS
        response=(u-due)/MS
        assert lag.min()>=0 and np.allclose(service+wait,response)
        d={k:x[ix] for k,x in freeze.items()}
        needed=d["required"]
        if name=="feedback":
            target=needed&(wait<=26.)
        elif name=="r10":
            target=eligible(d["head"],d["cut"],1.)
        elif name=="shuffle":
            calls=results[phase,"feedback"][1]
            noise=np.random.default_rng(32174).random((1,len(ix)))
            target=match(calls[None],needed[None],d["product"][None],noise)[0]
        else:
            target=needed if name=="noFeedback" else np.zeros_like(paid)
        assert np.array_equal(paid,target)
        if not current:
            template[("pre" if phase=="template" else "post")+"."+name]=service
        else:
            results[phase,name]=(service,paid,needed&~paid if name!=FIX else paid,pred,wait,response)
        meta.append(dict(phase=phase,arm=name,n=len(ix),**hardware(samples,events),mean=service.mean(),
             svc_p95=np.percentile(service,95),svc_max=service.max(),lag_mean=lag.mean()/MS,lag_max=lag.max()/MS,
             high_mean=service[paid].mean() if paid.any() else None,
             low_mean=service[~paid].mean() if (~paid).any() else None,
             hi_over=((service>24.)&paid).sum(),lo_over=((service>GAP)&~paid).sum(),
             wait_over=(wait>LIMIT-GAP).sum() if current else None))
    assert len(template)==6 and len(results)==15
    table("hardware.csv",meta)
    np.savez(OUT/"templates.npz",**template)
    return template,results


def scores(run,d,mask):
    values=measures(*(v[None] for v in run),{k:v[None] for k,v in d.items()},LIMIT,mask[None])
    # No arm borrows a timing here. Store mismatch with the earlier fallback code separately.
    values["legacy_flag_diff"]=values.pop("mismatch")
    return dict(**report(values),late25=((run[-1]>25.)&mask).sum())


def counterfactual(name,obs,full,low,fixed,d):
    if name==FIX:
        yield "same",fixed,obs[1]
        return
    need=d["required"]
    actual=obs[1]
    svc=np.where(need&~actual,low,full)
    yield "same",svc,actual
    if name=="feedback":
        allow,wait=causal(full[None],low[None],need[None],GAP,LIMIT)
        yield "feedback",np.where(need&~allow[0],low,full),allow[0]


def compare(phase,name,obs,template,d,ix):
    wait=obs[-2]
    response=obs[-1]
    need=d["required"]
    paths={"fixedRealized":(obs[0],obs[1]),"C17":(d[BASE+".ms"],d[LOW+".ms"],d[FIX+".ms"])}
    for tag in ("pre","post"):
        paths[tag]=tuple(template[tag+"."+k][ix] for k in TEMPLATE)
    for src,data in paths.items():
        variants=(("same",*data),) if src=="fixedRealized" else counterfactual(name,obs,*data,d)
        for mode,svc,call in variants:
            simwait,simout=fifo(svc[None],np.array([GAP]))
            if src=="fixedRealized":
                assert np.all(wait>=simwait[0]-1.e-7)
            pred=obs[3] if mode=="same" else np.where(call,d[BASE+".flag"],d["first"])
            row=(svc,call,need&~call if name!=FIX else call,pred,simwait[0],simout[0])
            result=scores(row,d,np.ones(len(svc),bool))
            yield dict(phase=phase,arm=name,source=src,action=mode,**result,
                   call_diff=(call!=obs[1]).sum(),flag_diff=(pred!=obs[3]).sum(),
                   time_diff=((simout[0]>LIMIT)!=(response>LIMIT)).sum(),
                   signed_time=(simout[0]-response).mean(),mae=np.mean(abs(simout[0]-response)),
                   svc_mae=np.mean(abs(svc-obs[0])),p95_gap=np.percentile(simout[0],95)-np.percentile(response,95))


def main():
    run,source=parents()[:2]
    info=read(run)
    assert not info["pilot"] and info["source"]==source
    assert info["gap"]==GAP==14 and info["limit"]==LIMIT==50 and tuple(info["arms"])==LIVE
    uuid,samples=exclusive(run)
    with np.load(parent_file(source,"service.npz")) as f:
        raw={k:f[k] for k in f}
    with np.load(parent_file(read(source)["seq"],"orders.npz")) as f:
        indices={k:f[k][0].astype(int) for k in ("dev_log","one_1000")}
        indices["dev_repeat"]=indices["dev_log"]
    logs=read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(logs)==info["checks"]==46372
    template,obs=reconstruct(run,raw,logs,indices)
    meta=[];by=[];pairs=[]
    for (phase,arm),values in obs.items():
        expired()
        ix=indices[phase]
        d={k:v[ix] for k,v in raw.items()}
        result=scores(values,d,np.ones(len(ix),bool))
        meta.append(dict(phase=phase,arm=arm,**result))
        for i,p in enumerate(P):
            by.append(dict(phase=phase,arm=arm,product=p,**scores(values,d,d["product"]==i)))
        pairs.extend(compare(phase,arm,values,template,d,ix))
        print(phase,arm,*(round(result[k],5) for k in ("paid","on_rate","fpr","late","p95")),flush=True)
    for name,data in (("summary",meta),("by",by),("compare",pairs)):
        table(name+".csv",data)
    save("summary.json",dict(run=run,source=source,n=len(meta),checks=len(logs),uuid=uuid,samples=samples))
if __name__=="__main__":
    main()
