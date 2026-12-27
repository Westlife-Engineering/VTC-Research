"""Audit DINO10 on the exact calls recorded by the one-RGB process.

The reference criteria come from DINO3a and DINO4, pre-dating the service.
A shuffled score uses the observed prefix if forced to stop immediately.
"""
from collections import defaultdict
from dataclasses import asdict
import numpy as np
from common import expired,save,read_jsonl,parent_file
from accelerated.tail import bootstrap
from accelerated.verify import exclusive
from contrast.score import P
from evidence.verify import groups
from scorecard import read,parents,metric,dump_metrics,table
from smalltower.pairs import SIZES,formula,online
from smalltower.service import TILES,plans,shuffle
from smalltower.times import p95_samples
from timing import stat


def cost(a,v):
    sides=[a.first]+([a.last] if v["called"] else [])
    assert len(v["raw"])==len(sides)==len(v["z"])==len(v["work"])==len(v["rounds"])
    dots=0
    for side,q,n in zip(sides,v["work"],v["rounds"],strict=True):
        patches=(side//14)**2
        tile=TILES[side]
        if not tile:
            assert (q,n)==(patches,1)
        else:
            assert (q,n) in ((64,1),(320,2),(320+patches,3))
        dots+=8*patches*(4*tile**2+q)
    return dict(patches=sum((s//14)**2 for s in sides),pixels=sum(s*s for s in sides),views=len(sides),
                dots=dots,rounds=sum(v["rounds"]),reads=len(sides),calls=int(v["called"]))


def audit(run):
    info=read(run)
    uuid,samples=exclusive(run)
    plan=plans()
    assert info["batch"]==1 and info["warm"]==10 and not info["probe"]
    assert info["arms"]=={k:asdict(v) for k,v in plan.items()}
    events=read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(events)==info["total"]==len(plan)*(2*506+6*10)
    offset=0
    aligned=defaultdict(list);items=[];setup=[];audit=[]
    for p in P:
        expired()
        rows,h,g,refs=groups(p)
        old=read(info["source"],p+".json")
        curves=read(info["curves"],p+".json")
        assert curves["ids"]==old["ids"]==[r["id"] for r in rows+h]
        meta=read(run,p+".json")
        dev=rows[16:]
        n=len(dev)
        assert meta["ids"]==[r["id"] for r in dev]
        assert meta["train"]==[r["id"] for r in rows[:16]]
        assert meta["references"]==[r["id"] for r in refs]
        items.extend(dev)
        current={}
        for s in SIZES:
            raw=np.asarray(curves["scores"][f"{s}.half.b12.global.cell2"])
            cfg=meta["fit"][str(s)]
            v=np.asarray(cfg["raw"])
            assert np.allclose(raw[:16],v,atol=2.e-6,rtol=0.)
            assert (cfg["mu"],cfg["sd"])==(v.mean(),v.std())
            assert np.array_equal(cfg["z"],(v-v.mean())/v.std())
            current[s]=raw
            stats=meta["stats"][str(s)]
            setup.append(dict(product=p,side=s,build_ms=stats["build"]["seconds"]*1000,
                fit_ms=stats["fit"]["seconds"]*1000,full_bytes=cfg["full_bytes"],
                coarse_bytes=sum(cfg["tile_bytes"].values()),resident_mib=meta["resident_mib"],
                max_error=np.max(abs(raw[:16]-v))))
        expected={}
        j=3*P.index(p)%len(plan)
        order=list(plan)[j:]+list(plan)[:j]
        for name,a in plan.items():
            x=np.asarray(old["z"]["D"+str(a.first)])
            if a.last:
                y=np.asarray(old["z"]["D"+str(a.last)])
                ref=old["plans"][a.key]
                score=formula(x,y,a.op)
                t=max(score[:16])
                assert score.tolist()==ref["score"] and t==ref["cut"]
                alert,call=online(x,y,t,a.op)
                assert np.flatnonzero(call).tolist()==ref["call"]
                if a.mode=="all":
                    call[:]=True
                if a.mode=="perm":
                    f=shuffle(p,n,int(call[16:16+n].sum()))
                    assert f==meta["forced"][name]
                    call[16:16+n]=f
                    alert=np.where(call,score,x)>t
            else:
                t=max(x[:16]);alert=x>t;call=np.zeros_like(alert)
            expected[name]=(alert,call,float(t))
        readings={};same={}
        for phase in ("warm","forward","reverse"):
            pos=list(range(n)) if phase!="warm" else list(range(10))
            if phase=="reverse":
                pos.reverse()
                order.reverse()
            for name in order:
                a=plan[name]
                gold,call,cut=expected[name]
                for i in pos:
                    v=events[offset]
                    offset+=1
                    assert (v["phase"],v["product"],v["arm"],v["index"],v["id"])==(phase,p,name,i,dev[i]["id"])
                    assert v["alert"]==gold[16+i] and v["called"]==call[16+i]
                    assert abs(v["threshold"]-cut)<1.e-4 and v["threshold"]==meta["cut"][name]
                    assert v["ms"]>0 and v["cpu_ms"]>=0
                    v.update(cost(a,v))
                    vals=(v["raw"],v["z"],v["alert"],v["called"],v["work"],v["rounds"])
                    assert same.setdefault((i,name),vals)==vals
                    for s,r,z in zip((a.first,a.last),v["raw"],v["z"]):
                        cfg=meta["fit"][str(s)]
                        assert abs(current[s][i+16]-r)<2.e-6 and z==(r-cfg["mu"])/cfg["sd"]
                    if phase!="warm":
                        readings[name,i,phase]=v
        for name,a in plan.items():
            seq=[(readings[name,i,"forward"],readings[name,i,"reverse"]) for i in range(n)]
            aligned[name]+=seq
            if a.mode=="need":
                full=name.replace(".need",".all")
                rnd=name.replace(".need",".perm")
                assert all(u["alert"]==readings[full,i,"forward"]["alert"] for i,(u,w) in enumerate(seq))
                assert sum(u["called"] for u,w in seq)==sum(readings[rnd,i,"forward"]["called"] for i in range(n))
            audit.append(dict(product=p,arm=name,n=n,checked=10+2*n,max_error=max(v[0]["error"] for v in seq),
                  max_cut_error=abs(expected[name][2]-meta["cut"][name]),mean_ms=np.mean([e["ms"] for v in seq for e in v]),
                  calls=sum(v[0]["called"] for v in seq),tp=sum(v[0]["alert"] and r["label"] for v,r in zip(seq,dev)),
                  micro=sum(v[0]["alert"] and bool(r["tiny"]) for v,r in zip(seq,dev)),
                  fp=sum(v[0]["alert"] and not r["label"] for v,r in zip(seq,dev))))
    assert offset==len(events) and len(items)==506 and len(set(r["id"] for r in items))==506
    return uuid,samples,len(events),items,aligned,audit,setup


def evaluate(rows,events,comparisons):
    neg=np.asarray([not r["label"] for r in rows])
    tiny=np.asarray([bool(r["tiny"]) for r in rows])
    assert neg.sum()==231 and tiny.sum()==213
    hist=bootstrap(rows)
    whole=[];data={};pairs=[]
    for a,v in events.items():
        expired()
        def array(key):
            return np.asarray([[e[key] for e in pair] for pair in v])
        ms=array("ms")
        call=array("calls")[:,0]
        b=array("alert")[:,0]
        assert np.array_equal(array("alert")[:,1],b)
        d=dict(arm=a,**stat(ms.ravel()),forward_ms=ms[:,0].mean(),reverse_ms=ms[:,1].mean(),
             normal_ms=ms[neg].mean(),normal_p95=np.percentile(ms[neg],95),abnormal_ms=ms[~neg].mean(),
             cpu_ms=array("cpu_ms").mean(),peak_mib=array("peak_mib").max(),above_mib=array("above_mib").max(),
             reserved_mib=array("reserved_mib").max(),checks=len(v),calls=call.sum(),normal_calls=call[neg].sum(),
             tiny_calls=call[tiny].sum(),micro=b[tiny].sum(),fp=b[neg].sum(),tp=b[~neg].sum(),
             error=array("error").max())
        for k in ("patches","pixels","views","rounds","dots","reads"):
            z=array(k)[:,0]
            d[k]=z.mean()
            d[k+"_min"]=z.min()
            d[k+"_max"]=z.max()
        whole.append(d)
        data[a]=(d,hist@ms.mean(1)/506,p95_samples(ms,hist),b)
    for a,b in comparisons(whole):
        u,ma,qa,sa=data[a]
        v,mb,qb,sb=data[b]
        d=dict(arm=a,base=b,diff_ms=u["mean_ms"]-v["mean_ms"],diff95=u["p95_ms"]-v["p95_ms"],
          normal_diff=u["normal_ms"]-v["normal_ms"],diff_cpu=u["cpu_ms"]-v["cpu_ms"],
          diff_call=u["calls"]-v["calls"],rescue=int((sa&~sb&tiny).sum()),loss=int((~sa&sb&tiny).sum()),
          all_up=int((sa&~sb&~neg).sum()),all_down=int((~sa&sb&~neg).sum()),added=int((sa&~sb&neg).sum()),
          removed=int((~sa&sb&neg).sum()))
        for name,delta in (("mean",ma-mb),("p95",qa-qb)):
            d[name+"_lo"],d[name+"_hi"]=np.percentile(delta,[2.5,97.5])
        pairs.append(d)
    return whole,pairs


def comparisons(whole):
    plan=plans()
    return [(a,b) for a in plan if plan[a].mode=="need" for b in plan
            if plan[b].mode=="fixed" or a!=b and (plan[a].key==plan[b].key or plan[b].op=="mean")]


def main():
    run=parents()[0]
    uuid,nobs,checks,rows,v,q,setup=audit(run)
    whole,pairs=evaluate(rows,v,comparisons)
    for k,x in (("macro",whole),("paired",pairs),("product",q),("setup",setup)):
        table(k+".csv",x)
    dump_metrics([metric("DINO10","six-dev",r["arm"],"mean_ms",r["mean_ms"],"ms","macro.csv") for r in whole])
    save("summary.json",dict(source=run,uuid=uuid,samples=nobs,n=len(rows),checks=checks,
        scope="RGB to first host alarm; whole original uploaded once. All arms resident. Train setup and warmup excluded.",
        passes="Both passes count toward time. Counts and budget summaries refer to 506 distinct workpieces.",
        paired="arm minus base. 4096 paired resamples with products and label strata fixed, seed 704.",
        reads="Number of B12 tap reads. Each view includes one class token plus patches. 12 layers per view.",
        dots="Coarse, refinement, repeated, fallback pairs. No estimate of kernel launch or bandwidth."))


if __name__=="__main__":
    main()
