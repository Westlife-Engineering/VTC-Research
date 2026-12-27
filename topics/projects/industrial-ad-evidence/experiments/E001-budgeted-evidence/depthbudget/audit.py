"""D36d audit. Compare item by item to dense reads, independently materialize the returned pixels."""
import csv
import numpy as np
from collections import defaultdict
from accelerated.verify import exclusive
from common import expired,parent_file,read_jsonl,save,sha
from contrast.score import P
from depthbudget.design import data,shapes
from depthbudget.serve import settings,oracle
from dose.prefix import merge,single,tangent
from evidence.verify import groups,mask_pixels
from mapfusion.area import pixel_set
from mapfusion.audit import summarize,paired
from mapfusion.subpixel import SUB
from scorecard import parents,read,table
from smalltower.service import TILES
from smalltower.stream import cycle


def digest(v,n,mask,cache):
    pts=tuple(v["center"])
    style=shapes(pts,n)
    assert style==v["shape"]
    key=(n,pts,style)
    if key not in cache:
        if style=="axis":
            ax=tangent(pts,n)
            ids=merge(single(pts[0],n,ax),single(pts[1],n,ax))[0][:2048]
        else:
            ids=pixel_set(pts,n,2048)
        assert len(ids)==len(np.unique(ids))==2048 and min(ids)>=0 and max(ids)<1024**2
        ratio=0. if mask is None else np.isin(ids,mask,assume_unique=True).mean()*2048/len(mask)
        cache[key]=sha(ids.astype(np.int32).tobytes()),ratio
    ref,ratio=cache[key]
    assert ref==v["sha"]
    return ratio


def check(v,a,expect,raw,ix,where,err):
    t,pred,call,last,score=expect
    i=v["index"]
    assert (v["flag"],v["called"],v["last"])==(pred[i],call[i],last[i])
    assert v["flag"]==(v["score"]>v["cut"])
    assert (v["second"] is not None)==call[i]
    err["cut"]=max(err["cut"],abs(v["cut"]-t))
    err["score"]=max(err["score"],abs(v["score"]-score[i]))
    n=(a.side//14)**2
    tile=TILES[a.side]
    work=18*v["flag"]
    rounds=0
    for name,tag in (("first",a.first),("second",a.last)):
        d=v[name]
        if d is None:
            continue
        z=raw[tag]
        assert d["ix"]==ix[tag][i+16].tolist()
        err["raw"]=max(err["raw"],abs(d["raw"]-z[i+16]))
        err["z"]=max(err["z"],abs(d["z"]-(z[i+16]-z[:16].mean())/z[:16].std()))
        allowed=((64,1),(320,2),(320+n,3)) if tile else ((n,1),)
        assert (d["work"],d["rd"]) in allowed
        rounds+=d["rd"]
        work+=d["work"]
    assert err["raw"]<3.e-6 and max(err.values())<2.e-4
    assert v["ms"]>0 and v["cpu_ms"]>0 and np.isfinite(v["ms"])
    if v["flag"]:
        assert v["center"]==where[a.last if v["last"] else a.first][i].tolist()
    else:
        assert v["sha"] is v["center"] is v["shape"] is None
    return dict(patches=n,full_queries=work,rounds=rounds,blocks=12 if call[i] else a.depth,
                dots=8*n*(work+4*tile**2*(1+v["called"])))


def account(items,arms,target):
    by={k:[r for r in items if r["arm"]==k] for k in arms}
    cost=lambda k:np.array([[r["forward"],r["reverse"]] for r in by[k]])
    end=cost(f"{target}.far32.12.only.fixed")
    parts=[]
    for depth in (6,9,11):
        base=f"{target}.far32.{depth}"
        key=base+".r15.need"
        a,b,c=map(cost,(key,base+".r15.full",base+".only.fixed"))
        assert all((v["alert"],v["digest"])==(r["alert"],r["digest"])
                   for v,r in zip(by[key],by[base+".r15.full"],strict=True))
        take=np.array([r["called"] for r in by[key]],bool)
        for gate,mask in (("all",take|~take),("read",take),("stop",~take)):
            def row(x):
                return x[mask].mean()
            parts.append(dict(arm=key,gate=gate,n=mask.sum(),fixed=row(end),need=row(a),full=row(b),
                              early=row(c),overhead=row(b-end),avoided=row(b-a),net=row(a-end),
                              vs_early=row(a-c),forward=(a-end)[mask,0].mean(),reverse=(a-end)[mask,1].mean()))
    return parts


def main():
    job,quality=parents()[:2]
    uuid,samples=exclusive(job)
    info=read(job)
    src=info["source"]
    assert read(quality)["source"]==src
    target=info["target"]
    arms=settings(target)
    assert not info["pilot"] and list(arms)==info["arms"]
    events=read_jsonl(parent_file(job,"latency.jsonl"))
    assert len(events)==info["checks"]==len(arms)*1072
    with parent_file(quality,"by.csv").open() as f:
        linked={(v["product"],v["arm"]):v for v in csv.DictReader(f)}
    off=0
    results=[];setup=[];items=[];by=[]
    err=defaultdict(float)
    for p in P:
        expired()
        rows,_,_,refs=groups(p)
        ids,raw,pair,where=data(p,src)
        meta=read(job,p+".json")
        dev=rows[16:]
        assert meta["ids"]==ids==[r["id"] for r in rows]
        assert meta["refs"]==[r["id"] for r in refs]
        for tag,v in meta["train"].items():
            err["fit"]=max(err["fit"],np.max(abs(v-raw[tag][:16])))
        assert err["fit"]<3.e-6
        setup.append(dict(product=p,base=meta["base"],bank_ms=meta["bank"]["seconds"]*1000,
                          fit_ms=meta["setup"]["seconds"]*1000))
        expected={k:oracle(a,p,raw) for k,a in arms.items()}
        items.extend(dev)
        log=defaultdict(list)
        for phase,order,idx in cycle(dev,list(arms),p):
            for k in order:
                for i in idx:
                    v=events[off];off+=1
                    assert (v["phase"],v["arm"],v["index"],v["product"],v["id"])==(phase,k,i,p,dev[i]["id"])
                    extra=check(v,arms[k],expected[k],raw,pair,where,err)
                    log[k,i].append((v,extra))
        with np.load(parent_file(quality,p+".npz")) as f:
            ratios={k:dict(zip(f["tiny"],f[k][:,1],strict=True)) for k in where}
        for i,r in enumerate(dev):
            cache={}
            mask=None
            if r["tiny"]:
                y,x=mask_pixels(r["mask_path"],r["mask_sha256"])
                mask=y*1024+x
                assert r["label"] and len(mask)==r["mask_pixels"]
            for k,a in arms.items():
                (f,counts),(b,_)=log[k,i][-2:]
                assert f["phase"]=="forward" and b["phase"]=="reverse"
                for v,_ in log[k,i]:
                    assert all(v[j]==f[j] for j in ("first","second","called","last","flag","score","cut","sha","center","shape"))
                tag=a.last if f["last"] else a.first
                value=digest(f,a.side//14*SUB,mask,cache) if f["flag"] else 0.
                assert value==ratios[tag].get(i,0.)*f["flag"]
                results.append(dict(arm=k,product=p,id=r["id"],positive=int(r["label"]),tiny=int(r["tiny"]),
                            called=int(f["called"]),alert=int(f["flag"]),cover2048=value,digest=f["sha"],
                            forward=f["ms"],reverse=b["ms"],cpu=.5*(b["cpu_ms"]+f["cpu_ms"]),
                            extra=max(f["above_mib"],b["above_mib"]),peak=max(f["peak_mib"],b["peak_mib"]),
                            reserved=max(f["reserved_mib"],b["reserved_mib"]),**counts))
        for k in arms:
            s=summarize([r for r in results if r["product"]==p and r["arm"]==k],p,(2048,))
            prev=linked[p,k]
            for j,old in (("micro","micro"),("fp","fp"),("normal_calls","normal"),("calls","calls"),
                            ("half2048","half"),("joint2048","hit")):
                assert s[j]==int(prev[old]),(p,k,j,s[j],prev[old])
            assert np.isclose(s["capture2048"]*s["tiny"],float(prev["capture"]))
            if k.endswith(".draw"):
                assert prev["calls"]==linked[p,k.replace(".draw",".need")]["calls"]
            by.append(s)
        print(p,off,dict(err),flush=True)
    assert off==len(events) and len(items)==506
    summary=[]
    for k in arms:
        r=[v for v in results if v["arm"]==k]
        s=summarize(r,"all",(2048,))
        for j in ("cpu","rounds","blocks"):
            s[j]=np.mean([v[j] for v in r])
        summary.append(s)
    refs=[k for k,a in arms.items() if a.side==target and a.key=="far32" and
        (a.mode=="r15" and a.route=="need" or a.mode=="only" and a.depth>=11)]
    refs+=["588.g2.12.only.fixed","672.far32.12.only.fixed"]
    pairs,scenarios=paired(results,items,list(arms),refs)
    for name,out in dict(summary=summary,paired=pairs,scenario=scenarios,all=results,by=by,
                         setup=setup,account=account(results,arms,target)).items():
        table(name+".csv",out)
    save("summary.json",dict(source=job,quality=quality,target=target,uuid=uuid,samples=samples,
        events=off,items=len(items),check=dict(err),arms=len(arms),batch=1,repeats=2,warm=10))

if __name__=="__main__":
    main()
