"""D39c. Verify all events, pixels, strata and paired costs using D36j's protocol."""
import numpy as np
from collections import defaultdict
from common import expired,parent_file,read_jsonl,save
from accelerated.verify import exclusive
from contrast.score import P
from depthbudget.audit import digest
from depthbudget.early import VIEWS,MID,LAST,LOW,targets
from depthbudget.early_audit import cost,stats,transfers
from actionvalue import serve, union as combined
from actionvalue.strata import audit
from evidence.verify import groups,mask_pixels
from mapfusion.audit import paired
from mapfusion.subpixel import SUB
from scorecard import parents,read,table
from smalltower.pairs import cutoff_law
from smalltower.stream import cycle


def main():
    run,prior=parents()[:2]
    union="either11" in read(run)["arms"]
    module=combined if union else serve
    ARMS,policies,verify=module.ARMS,module.policies,module.verify
    main_arm,draw_arm=("either11","replay11") if union else ("axis11","drawAxis11")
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
        expected=policies(p,raw,pair,where)
        sweep=policies(p,raw,pair,where,neg)
        assert np.array_equal(sweep[main_arm]["extra"].sum(1),sweep[draw_arm]["extra"].sum(1))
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
                    assert all(v.get(k)==a.get(k) for k in ("flag","called","first","cut","tail","work","rd","center","sha","shape","proposal","wide_mix"))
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
    if union:
        assert checks["either11"]["half2048"]==128 and checks["either11"]["paid"]==69
        assert checks["either11"]["up"]==12 and checks["either11"]["down"]==1
    else:
        assert checks["only11"]["half2048"]==130
    assert checks["axis11"]["half2048"]==125 and checks["axis11"]["paid"]==36
    assert checks["axis11"]["up"]==9 and checks["axis11"]["down"]==1
    shared=audit(trials,parents()[2],union)
    diff,scenario=paired(trials,items,list(ARMS),ARMS)
    for key,rows in dict(summary=summary,by=by,all=trials,setup=setup,paired=diff,scenario=scenario).items():
        table(key+".csv",rows)
    save("summary.json",dict(source=run,quality=prior,anchor=source,uuid=uuid,samples=samples,
                             events=off,shared=shared,items=len(items),arms=len(ARMS),batch=1,warm=10,repeats=2))

if __name__=="__main__":
    main()
