"""D36f audit. Compare rescaling, suffix execution and deferred earlier lookup on one GPU."""
from collections import defaultdict
import csv
import numpy as np
from accelerated.verify import exclusive
from common import expired,save,parent_file,read_jsonl
from contrast.score import P
from depthbudget.audit import digest
from depthbudget.cache import plans,labels,oracle,actions
from depthbudget.design import derive,ranks,shapes
from evidence.verify import groups,mask_pixels
from mapfusion.audit import paired,summarize
from mapfusion.subpixel import SUB
from scorecard import parents,read,table
from smalltower.service import TILES
from smalltower.stream import cycle,request

MID="784.far32.11"
END="784.far32.12.only."
LOW="280.g2.12.r15."


def check(a,v,oracle0,raw,pair,where,err):
    i=v["index"]
    cut,flag,take,last,value=oracle0
    assert (v["flag"],v["called"],v["last"])==(flag[i],take[i],last[i])
    assert v["flag"]==(v["score"]>v["cut"])
    assert (v["second"] is not None)==take[i]
    third=v.get("third_read")
    assert (third is not None)==(a.route=="back784" and flag[i])
    err["score"]=max(err["score"],abs(v["score"]-value[i]))
    err["cut"]=max(err["cut"],abs(v["cut"]-cut))
    rounds=dots=work=reads=0
    tags=[(a.first,v["first"]),(a.last,v["second"]),(MID,third)]
    for k,w in tags:
        if w is None:
            continue
        q=raw[k]
        assert pair[k][i+16].tolist()==w["ix"]
        err["raw"]=max(err["raw"],abs(w["raw"]-q[i+16]))
        err["z"]=max(err["z"],abs(w["z"]-(q[i+16]-q[:16].mean())/q[:16].std()))
        s=int(k[:3])
        tile=TILES[s];n=(s//14)**2
        assert (w["work"],w["rd"]) in (((64,1),(320,2),(320+n,3)) if tile else ((n,1),))
        reads+=1
        work+=w["work"]
        rounds+=w["rd"]
        dots+=8*n*(4*tile**2+w["work"])
    assert err["raw"]<3.e-6 and max(err.values())<2.e-4
    active=MID if third else a.last if v["last"] else a.first
    side=int(active[:3])
    if flag[i]:
        assert v["center"]==where[active][i].tolist()
        work+=18
        dots+=8*(side//14)**2*18
    else:
        assert v["center"] is v["shape"] is v["sha"] is None
    patches=(a.side//14)**2
    blocks=a.depth
    if take[i] and a.side==280:
        patches+=(int(a.last[:3])//14)**2
        blocks+=12
    elif take[i]:
        blocks=12
    return dict(dots=dots,patches=patches,blocks=blocks,full_queries=work,rounds=rounds,reads=reads,active=active)


def assess(a,p,raw,tiny,neg,area):
    cut,mass,x,z,flag,q=derive(a,raw,neg)
    call=actions(a,flag,q,ranks(p,len(x))[0])
    use=np.zeros_like(call) if a.route=="first784" else call
    orig=area[a.first]
    opt=area[MID if a.route=="back784" else a.last]
    alarm=flag[:,tiny]
    cov=np.where(use[:,tiny],opt,orig)*alarm
    half=cov>=.5
    res=dict(m14=mass@alarm[1:].mean(1),m14_half=mass@half[1:].mean(1),m14_cover=mass@cov[1:].mean(1),
             m14_calls=mass@call[1:].mean(1))
    if a.route in ("draw11","draw784"):
        eligible=~q
        prob=(flag&eligible).sum(1)/np.maximum(1,eligible.sum(1))
        w=np.where(q[:,tiny],1.,prob[:,None])
        exact=(w*(opt>=.5)+(1-w)*(orig>=.5))*alarm
        res.update(shuffle_half=exact[0].sum(),m14_shuffle=mass@exact[1:].mean(1))
    return res,dict(half2048=half[0].sum(),calls=call[0].sum(),fp=flag[0,neg].sum(),
                    micro=alarm[0].sum(),joint2048=(cov[0]>0).sum())


def main():
    run,quality,exchange=parents()[:3]
    cfg=read(run);job=cfg["source"]
    assert read(quality)["source"]==job and read(exchange)["source"]==quality
    uuid,samples=exclusive(run)
    opts=plans()
    assert not cfg["pilot"] and list(opts)==cfg["arms"]
    with parent_file(quality,"by.csv").open() as f:
        known={(v["product"],v["arm"]):v for v in csv.DictReader(f)}
    with parent_file(exchange,"swaps_by.csv").open() as f:
        swap={(v["product"],v["report"]):v for v in csv.DictReader(f)
              if v["side"]=="784" and v["key"]=="far32" and v["judge"]=="12"}
    events=read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(events)==cfg["checks"]==1072*len(opts)
    off=0
    trials=[];items=[];by=[];setup=[]
    err=defaultdict(float)
    for p in P:
        expired()
        ids,raw,pair,where=labels(job,p)
        rows,_,_,refs=groups(p)
        dev=rows[16:];items.extend(dev)
        meta=read(run,p+".json")
        assert meta["ids"]==ids==[r["id"] for r in rows]
        assert meta["refs"]==[r["id"] for r in refs]
        for k,z in meta["train"].items():
            err["fit"]=max(err["fit"],np.max(abs(z-raw[k][:16])))
        assert err["fit"]<3.e-6
        setup.append(dict(product=p,base=meta["base"],bank_ms=meta["bank"]["seconds"]*1000,
                          fit_ms=meta["setup"]["seconds"]*1000))
        expected={k:oracle(a,raw,p) for k,a in opts.items()}
        log=defaultdict(list)
        for phase,order,idx in cycle(dev,list(opts),p):
            for k in order:
                for i in idx:
                    v=events[off];off+=1
                    assert (v["phase"],v["arm"],v["product"],v["index"],v["id"])==(phase,k,p,i,dev[i]["id"])
                    assert v["ms"]>0 and v["cpu_ms"]>0 and np.isfinite(v["ms"])
                    counts=check(opts[k],v,expected[k],raw,pair,where,err)
                    log[k,i].append((v,counts))
        tiny=np.array([i for i,r in enumerate(dev) if r["tiny"]])
        neg=np.array([i for i,r in enumerate(dev) if not r["label"]])
        with np.load(parent_file(quality,p+".npz")) as f:
            np.testing.assert_array_equal(f["tiny"],tiny)
            area={k:f[k][:,1] for k in where if k in f}
        low=[]
        for i,r in enumerate(dev):
            cache={}
            mask=None
            if r["tiny"]:
                y,x=mask_pixels(r["mask_path"],r["mask_sha256"])
                mask=y*1024+x
                assert r["label"] and len(mask)==r["mask_pixels"]
                from reviewpath.audit import pairs
                center=where["280.g2.12"][i]
                pix=pairs(dict(side=280,center=center,style=shapes(center,20*SUB),digest=None),{}, {})
                low.append(np.isin(pix,mask,assume_unique=True).sum()/len(mask))
            for k in opts:
                (a,counts),(b,_)=log[k,i][-2:]
                assert a["phase"]=="forward" and b["phase"]=="reverse"
                for v,c in log[k,i]:
                    assert counts==c
                    assert all(v.get(j)==a.get(j) for j in ("flag","center","first","second","third_read","score",
                        "sha","called","last","cut","shape"))
                tag=counts["active"]
                ratio=digest(a,int(tag[:3])//14*SUB,mask,cache) if a["flag"] else 0.
                if a["flag"] and r["tiny"]:
                    assert ratio==(low[-1] if tag=="280.g2.12" else area[tag][len(low)-1])
                trials.append(dict(product=p,id=r["id"],arm=k,positive=int(r["label"]),tiny=int(r["tiny"]),
                   alert=int(a["flag"]),called=int(a["called"]),digest=a["sha"],cover2048=ratio,
                   forward=a["ms"],reverse=b["ms"],cpu=.5*(a["cpu_ms"]+b["cpu_ms"]),
                   extra=max(a["above_mib"],b["above_mib"]),peak=max(a["peak_mib"],b["peak_mib"]),
                   reserved=max(a["reserved_mib"],b["reserved_mib"]),**counts))
            for left,right in ((END+"cache11",END+"always11"),(END+"blank11",END+"fixed")):
                assert log[left,i][-1][0]["sha"]==log[right,i][-1][0]["sha"]
        area["280.g2.12"]=np.array(low)
        for k,a in opts.items():
            summary=summarize([v for v in trials if v["arm"]==k and v["product"]==p],p,(2048,))
            law,checklist=assess(a,p,raw,tiny,neg,area)
            summary.update(law)
            for j,value in checklist.items():
                assert summary[j]==value,(k,j,value)
            old=known.get((p,k))
            if a.route in ("cache9","cache11","always11"):
                old=swap[p,"9" if a.route=="cache9" else "11"]
            if old:
                assert int(old["half"])==summary["half2048"] and np.isclose(float(old["m14_half"]),summary["m14_half"])
            by.append(summary)
        for left,right in ((END+"cache11",END+"draw11"),(LOW+"positive784",LOW+"draw784")):
            assert expected[left][2].sum()==expected[right][2].sum()
        print(p,off,dict(err),flush=True)
    assert off==len(events) and len(items)==506
    allrows=[]
    for k in opts:
        r=[v for v in trials if v["arm"]==k]
        s=summarize(r,"all",(2048,))
        for j in ("cpu","rounds","blocks","reads"):
            s[j]=np.mean([v[j] for v in r])
        for j in ("m14","m14_half","m14_cover","m14_calls","shuffle_half","m14_shuffle"):
            values=[v[j] for v in by if v["arm"]==k and j in v]
            if values:
                assert len(values)==6
                s[j]=(np.sum if j=="shuffle_half" else np.mean)(values)
        allrows.append(s)
    base=[END+q for q in ("fixed","always11","cache11")]+[LOW+"positive784",MID+".only.fixed",
           "588.far32.12.only.fixed",MID+".r15.need","784.far32.9.r15.need"]
    diff,scenario=paired(trials,items,list(opts),base)
    for tag,x in dict(all=trials,summary=allrows,by=by,setup=setup,scenario=scenario,paired=diff).items():
        table(tag+".csv",x)
    save("summary.json",dict(source=run,quality=quality,exchange=exchange,uuid=uuid,samples=samples,
          check=dict(err),events=off,arms=len(opts),items=len(items),batch=1,warm=10,repeats=2))

if __name__=="__main__":
    main()
