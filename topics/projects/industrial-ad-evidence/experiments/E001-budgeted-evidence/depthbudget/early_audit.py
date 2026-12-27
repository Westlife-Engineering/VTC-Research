"""D36j. Check equal treatment of compulsory reports, exact extra load and item-level effects."""
import numpy as np
from collections import defaultdict
from common import expired,parent_file,read_jsonl,save
from accelerated.verify import exclusive
from contrast.score import P
from depthbudget.audit import digest
from depthbudget.early import ARMS,VIEWS,MID,LAST,LOW,targets,policies,verify
from evidence.verify import groups,mask_pixels
from mapfusion.audit import paired,summarize
from mapfusion.subpixel import SUB
from scorecard import parents,read,table
from smalltower.pairs import cutoff_law
from smalltower.service import TILES
from smalltower.stream import cycle


def cost(arm,v):
    yes=v["flag"]
    if arm in VIEWS:
        a=VIEWS[arm];side=a.side
        n=(side//14)**2
        w=v["first"]["work"]+18*yes
        return dict(patches=n,dots=8*n*(w+4*TILES[side]**2),full_queries=w,paid=0,required=0,
                    early=0,blocks=a.depth)
    call=v["called"]
    b=0
    if call:
        b=12 if (v["req"] and arm!="only11") or arm.endswith("12") else 11
    w=v["work"]+18*(yes and call)
    return dict(patches=400+3136*call,dots=8*(400*400+3136*(w+64*call)),full_queries=400+w,
                paid=int(v["extra"]),required=int(v["req"]),early=int(v["early"]),blocks=12+b)


def stats(p,arm,r):
    s=summarize(r,p,(2048,))
    for k in ("cpu","blocks"):
        s[k]=np.mean([v[k] for v in r])
    for k in ("paid","required","early"):
        s[k]=sum(v[k] for v in r)
    s["normal_paid"]=sum(v["paid"] for v in r if not v["positive"])
    assert s["paid"]+s["required"]==s["calls"]
    return s


def transfers(p,k,arm,decision,values,dev,neg,tiny,mass):
    f=decision["flag"];q=decision["req"];eligible=decision["early"]
    assignment=decision["extra"]
    extra=assignment.sum(1)
    mixed=values["mix"]
    later=values[LAST if arm.endswith("12") else MID]
    mandatory=values["shape"]
    take=assignment[:,tiny]
    active=eligible[:,tiny]
    inside=q[:,tiny]
    if k=="fixed":
        value=values[VIEWS[arm].first]*f[:,tiny]
    elif arm=="only11":
        value=later*f[:,tiny]
    else:
        value=np.where(inside,mandatory,np.where(take,later,mixed))*f[:,tiny]
    good=value>=.5
    base=np.where(inside,mandatory,mixed)*f[:,tiny]
    row=dict(m14=mass@f[1:,tiny].mean(1),m14_half=mass@good[1:].mean(1),
        m14_cover=mass@value[1:].mean(1),m14_calls=mass@decision["call"][1:].mean(1))
    if arm not in VIEWS and arm!="only11":
        assert np.all(~active|f[:,tiny])
        change=good.astype(float)-(base>=.5)
        assert not (change[~active]!=0).any()
        fraction=extra/np.maximum(1,eligible.sum(1))
        shuffle=(base>=.5)+fraction[:,None]*active*((later>=.5).astype(float)-(mixed>=.5))
        row.update(up=(change[0]>0).sum(),down=(change[0]<0).sum(),
                   shuffle=shuffle[0].sum(),m14_shuffle=mass@shuffle[1:].mean(1))
    return row,dict(half2048=good[0].sum(),fp=f[0,neg].sum(),micro=f[0,tiny].sum(),
                    calls=decision["call"][0].sum(),paid=extra[0])


def main():
    run,prior=parents()[:2]
    cfg=read(run)
    source=cfg["anchor"];job=cfg["source"]
    assert read(prior)["source"]==job
    assert cfg["arms"]==list(ARMS) and not cfg["pilot"]
    uuid,samples=exclusive(run)
    events=read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(events)==cfg["checks"]==1072*len(ARMS)
    off=0
    by=[];trials=[];items=[];setup=[]
    for p in P:
        expired()
        rows,_,_,refs=groups(p);dev=rows[16:]
        ids,raw,pair,where=targets(p,job,source)
        items.extend(dev)
        meta=read(run,p+".json")
        assert ids==[r["id"] for r in rows]==meta["ids"] and meta["refs"]==[r["id"] for r in refs]
        for k,v in meta["train"].items():
            np.testing.assert_allclose(v,raw[k][:16],rtol=0,atol=3.e-6)
        setup.append(dict(product=p,base=meta["base"],bank_ms=meta["bank"]["seconds"]*1000,
                          fit_ms=meta["setup"]["seconds"]*1000))
        tiny=np.array([i for i,r in enumerate(dev) if r["tiny"]])
        neg=np.array([i for i,r in enumerate(dev) if not r["label"]])
        mass=cutoff_law(neg)[1]
        expected=policies(p,raw,pair)
        sweep=policies(p,raw,pair,neg)
        assert np.array_equal(sweep["far11"]["extra"].sum(1),sweep["draw11"]["extra"].sum(1))
        with np.load(parent_file(prior,p+".npz")) as f:
            np.testing.assert_array_equal(tiny,f["tiny"])
            values={a.first:f[a.first][:,1] for a in VIEWS.values() if a.first!=LOW}
        with np.load(parent_file(read(source)["source"],p+".npz")) as f:
            assert f["ids"].tolist()==ids[16:]
            values.update(mix=f["280b12.mix"][tiny,1,1],shape=f["shape50.old"][tiny,1,1])
            for key in (MID,LAST):
                np.testing.assert_array_equal(values[key],f[key][tiny,1,1])
        log=defaultdict(list)
        for phase,order,idx in cycle(dev,ARMS,p):
            for arm in order:
                for i in idx:
                    v=events[off];off+=1
                    assert (v["phase"],v["arm"],v["product"],v["index"],v["id"])==(phase,arm,p,i,dev[i]["id"])
                    assert v["ms"]>0 and v["cpu_ms"]>0 and np.isfinite(v["ms"])
                    verify(v,arm,i,raw,pair,where,expected)
                    log[arm,i].append(v)
        for i,r in enumerate(dev):
            cache={}
            mask=None
            if r["tiny"]:
                y,x=mask_pixels(r["mask_path"],r["mask_sha256"])
                mask=1024*y+x
                assert r["label"] and len(mask)==r["mask_pixels"]
            for arm in ARMS:
                a,b=log[arm,i][-2:]
                assert a["phase"]=="forward" and b["phase"]=="reverse"
                for v in log[arm,i]:
                    assert all(v.get(k)==a.get(k) for k in ("flag","called","first","cut","tail","work","rd","center","sha","shape"))
                if arm not in VIEWS and arm!="only11" and not a["early"]:
                    old=log["mixed",i][-1]
                    assert (old["flag"],old["tail"],old["sha"])==(a["flag"],a["tail"],a["sha"])
                k=expected[arm]["kind"][i]
                n=20 if k=="mix" else 42 if k.startswith("588") else 56
                cover=digest(a,n*SUB,mask,cache) if a["flag"] else 0.
                if a["flag"] and r["tiny"]:
                    assert cover==values[k][np.searchsorted(tiny,i)]
                trials.append(dict(arm=arm,product=p,id=r["id"],positive=int(r["label"]),tiny=int(r["tiny"]),
                              alert=int(a["flag"]),called=int(a["called"]),digest=a["sha"],cover2048=cover,
                              forward=a["ms"],reverse=b["ms"],cpu=(a["cpu_ms"]+b["cpu_ms"])*.5,
                              peak=max(a["peak_mib"],b["peak_mib"]),extra=max(a["above_mib"],b["above_mib"]),
                              reserved=max(a["reserved_mib"],b["reserved_mib"]),**cost(arm,a)))
        for arm in ARMS:
            s=stats(p,arm,[v for v in trials if v["product"]==p and v["arm"]==arm])
            m,ref=transfers(p,"fixed" if arm in VIEWS else "dynamic",arm,sweep[arm],values,dev,neg,tiny,mass)
            assert all(s[k]==v for k,v in ref.items()),(p,arm,s,ref)
            by.append(dict(**s,**m))
        print(p,off,flush=True)
    assert off==len(events) and len(items)==506
    summary=[]
    for arm in ARMS:
        s=stats("all",arm,[v for v in trials if v["arm"]==arm])
        for key in ("m14","m14_half","m14_cover","m14_calls","up","down","shuffle","m14_shuffle"):
            x=[r[key] for r in by if r["arm"]==arm and key in r]
            if x:
                s[key]=(np.mean if key.startswith("m14") else np.sum)(x)
        summary.append(s)
    checks={s["arm"]:s for s in summary}
    assert checks["high11"]["half2048"]==128 and checks["mixed"]["half2048"]==117
    assert checks["high11"]["paid"]==168 and checks["mixed"]["required"]==156
    assert checks["only11"]["half2048"]==130
    diff,scenario=paired(trials,items,list(ARMS),("fixed11","fixed12","fixed588","mixed","high11","far11","draw11"))
    for key,rows in dict(summary=summary,by=by,all=trials,setup=setup,paired=diff,scenario=scenario).items():
        table(key+".csv",rows)
    save("summary.json",dict(source=run,quality=prior,anchor=source,uuid=uuid,samples=samples,
                             events=off,items=len(items),arms=len(ARMS),batch=1,warm=10,repeats=2))

if __name__=="__main__":
    main()
