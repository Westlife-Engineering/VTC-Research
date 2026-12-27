"""Audit every timed call against independently generated scores and schedules."""
import numpy as np
from collections import defaultdict
from common import expired,parent_file,read_jsonl,save
from contrast.score import P
from evidence.verify import groups
from scale.score import alerts
from scorecard import read,parents,table,metric,dump_metrics,roc_weights
from accelerated.verify import exclusive
from accelerated.tail import bootstrap
from smalltower.measure import SMALL,QWEN,qkey
from smalltower.stream import ARMS
from timing import stat


def audit(run):
    summary=read(run)
    uuid,nobs=exclusive(run)
    events=read_jsonl(parent_file(run,"latency.jsonl"))
    assert summary["warm"]==10 and summary["batch"]==1 and summary["workers"]==4
    task="DINO3b" if "u" in summary else "DINO5b"
    arms=(dict.fromkeys((*QWEN,*SMALL)) if task=="DINO3b" else ARMS)
    assert len(events)==summary["total"]==len(arms)*(2*506+6*10)
    allrows=[];offset=0;aligned=defaultdict(list);per=[]
    for p in P:
        expired()
        rows,h,g,refs=groups(p)
        meta=read(run,p+".json")
        dev=rows[16:];n=len(dev);allrows+=dev
        assert meta["ids"]==[r["id"] for r in dev]
        assert meta["train"]==[r["id"] for r in rows[:16]]
        assert meta["references"]==[r["id"] for r in refs]
        raw=read(summary["curves"],p+".json")
        assert raw["ids"]==[r["id"] for r in rows+h]
        old=read(summary["u"],p+".json") if task=="DINO3b" else None
        if old:
            assert old["ids"]==raw["ids"]
        gold={};seen={};timed={}
        for a in arms:
            error=0.
            if a in QWEN:
                plan=old["plans"]["full"][qkey(a)]
                s=np.asarray(plan["scores"])
                depth=plan["depth"]
                assert np.isclose(meta["cut"][a],max(s[:16]),atol=1e-10,rtol=0)
            else:
                side,mode=SMALL[a] if a in SMALL else (ARMS[a][0],"global")
                s=np.asarray(raw["scores"][f"{side}.half.b12.{mode}.cell2"])
                depth=[12]*len(s)
                fit=meta["small"][a]["fit"] if a in SMALL else meta["meta"][str(side)]["fit"][a]["scores"]
                error=float(abs(s[:16]-fit).max())
                assert meta["cut"][a]==max(fit) and error<2.e-6
            gold[a]=s,depth
            pos,neg=g["pos"],g["neg"]
            tiny=pos[g["tiny"][pos]]
            alert=s>max(s[:16])
            per.append(dict(product=p,arm=a,n=n,micro=alert[tiny].sum(),tp=alert[pos].sum(),fp=alert[neg].sum(),
                n_tiny=len(tiny),n_pos=len(pos),n_neg=len(neg),m14=alerts(s[tiny,None]>s[neg],14).mean(),
                roc05=roc_weights(s,neg)[tiny].mean(),fit_error=error))
        j=3*P.index(p)%len(arms)
        order=list(arms)[j:]+list(arms)[:j]
        for phase in ("warm","forward","reverse"):
            pos=list(range(n))
            if phase=="warm":
                pos=pos[:10]
            if phase=="reverse":
                pos.reverse()
                order.reverse()
            for a in order:
                s,depth=gold[a]
                for i in pos:
                    v=events[offset]
                    offset+=1
                    assert (v["phase"],v["product"],v["id"],v["index"],v["arm"])==(phase,p,dev[i]["id"],i,a)
                    k=i+16
                    assert v["alert"]==bool(s[k]>max(s[:16])) and v["threshold"]==meta["cut"][a]
                    assert v["depth"]==depth[k] and v["ms"]>0 and v["cpu_ms"]>=0
                    if a in QWEN:
                        taps=[8,12,20] if a=="Qtri" else [depth[k]]
                        assert taps[len(v["z"])-1]==depth[k] and len(v["z"])==len(v["raw"])
                        for d,q,z in zip(taps,v["raw"],v["z"]):
                            b=old["plans"]["full"]["only"+str(d)]["scores"][k]
                            mu,sd=old["norm"]["full"][str(d)]
                            assert abs(b-z)<1.e-10 and abs((q-mu)/sd-z)<1.e-10
                    else:
                        assert abs(v["raw"][0]-s[k])==v["error"]<2.e-6
                        if a in ARMS:
                            side,mode,how=ARMS[a]
                            nsite=(side//14)**2
                            code=(v["work"],v["calls"],v["last"])
                            if how=="all":
                                assert code==(nsite,1,nsite)
                            else:
                                assert code in ((64,1,64),(320,2,256),(320+nsite,3,nsite))
                    key=(v["raw"],v["alert"],v["depth"],v.get("work"))
                    assert seen.setdefault((a,i),key)==key
                    if phase!="warm":
                        timed[a,i,phase]=v
        for a in arms:
            aligned[a].extend([(timed[a,i,"forward"],timed[a,i,"reverse"]) for i in range(n)])
    assert offset==len(events) and len(allrows)==506 and len(set(r["id"] for r in allrows))==506
    return task,uuid,nobs,events,allrows,dict(aligned),per


def p95_samples(x,count):
    """Paired whole workpieces, retaining both passes. Linear percentile."""
    z=x.ravel()
    u=np.argsort(z)
    h=.95*(len(z)-1)
    lo=int(h)
    w=h-lo
    c=np.cumsum(count[:,u//2],axis=1,dtype=np.int32)
    return z[u[np.argmax(c>lo,axis=1)]]*(1-w)+z[u[np.argmax(c>lo+1,axis=1)]]*w


def edges(task,arms):
    if task=="DINO3b":
        return [(a,b) for a in ("D336","D672","D784","D896","Qtri") for b in ("Qtri","Q14","D336","D672") if a!=b]+[
                ("D392","L392"),("D672","L672")]
    out=[]
    for a,(s,m,h) in arms.items():
        if h=="t4":
            out.append((a,f"{s}.{m}.all"))
        if m=="graph":
            out.append((a,f"{s}.eager.{h}"))
            if h=="t4":
                out.append((a,f"{s}.eager.all"))
    return out


def timing(task,rows,records,per):
    pieces=[];pairs=[];averages={}
    count=bootstrap(rows)
    neg=np.array([not r["label"] for r in rows])
    tiny=np.array([bool(r["tiny"]) for r in rows])
    assert (neg.sum(),tiny.sum())==(231,213)
    for a,events in records.items():
        expired()
        def array(k):
            return np.array([[e[k] for e in v] for v in events])
        x=array("ms")
        alert=array("alert")[:,0]
        parts=[r for r in per if r["arm"]==a]
        tp=int(np.sum(alert&~neg))
        micro=int(np.sum(alert&tiny))
        fp=int(np.sum(alert&neg))
        assert [tp,micro,fp]==[sum(v[k] for v in parts) for k in ("tp","micro","fp")]
        d=dict(arm=a,**stat(x.ravel()),forward_ms=x[:,0].mean(),reverse_ms=x[:,1].mean(),
             normal_ms=x[neg].mean(),abnormal_ms=x[~neg].mean(),cpu_ms=array("cpu_ms").mean(),
             peak_mib=array("peak_mib").max(),above_mib=array("above_mib").max(),reserved_mib=array("reserved_mib").max(),
             max_error=max([v["fit_error"] for v in parts]+[e["error"] or 0 for item in events for e in item]),
             work=0 if task=="DINO3b" else array("work").mean(),depth=array("depth").mean(),
             tp=tp,micro=micro,fp=fp,m14=np.mean([v["m14"] for v in parts]),roc05=np.mean([v["roc05"] for v in parts]))
        pieces.append(d)
        averages[a]=d,count@x.mean(1)/len(rows),p95_samples(x,count),alert
        print(a,*(round(d[k],5) for k in "mean_ms p50_ms p95_ms cpu_ms micro fp m14".split()))
    for a,b in edges(task,ARMS):
        left,ma,qa,sa=averages[a]
        right,mb,qb,sb=averages[b]
        d=dict(arm=a,base=b,diff_ms=left["mean_ms"]-right["mean_ms"],diff95=left["p95_ms"]-right["p95_ms"],
               rescue=int((sa&~sb&tiny).sum()),loss=int((~sa&sb&tiny).sum()),
               added=int((sa&~sb&neg).sum()),removed=int((~sa&sb&neg).sum()))
        for name,z in (("mean",ma-mb),("p95",qa-qb)):
            d[name+"_lo"],d[name+"_hi"]=np.percentile(z,[2.5,97.5])
        pairs.append(d)
    return pieces,pairs


def main():
    run=parents()[0]
    task,uuid,nobs,events,rows,b,per=audit(run)
    agg,pairs=timing(task,rows,b,per)
    table("macro.csv",agg)
    table("paired.csv",pairs)
    table("product.csv",per)
    dump_metrics([metric(task,"six-dev",r["arm"],"mean_ms",r["mean_ms"],"ms","macro.csv") for r in agg])
    save("summary.json",dict(source=run,task=task,uuid=uuid,samples=nobs,checks=len(events),products=P,n=len(rows),
         setup="Cold build and fit excluded; metadata per product and arm in source. Shared CPU. Co-resident banks.",
         stats="All 1012 calls, excluding warmup, linear p95. Paired differences arm minus base.",
         intervals="4096 paired stratified resamples by product and label (normal, tiny, other), both passes intact. Seed 704."))


if __name__=="__main__":
    main()
