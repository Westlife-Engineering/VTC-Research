"""DINO37h. Independent accounting of prefix signals, selected suffix, workload and pixels."""
import numpy as np
from accelerated.verify import exclusive
from common import expired,parent_file,read_jsonl,sha
from contrast.score import P
from evidence.verify import groups
from reexpand.audit import account,complexity,fractions,output
from reexpand.allocation import margin,signals
from reexpand.router import STATIC,DYNAMIC,KEYS,PAIRS,LOW,HIGH,assignments,expected
from reexpand.service import truth,verify,index
from reservoir.audit_live import records,results
from reviewpath.audit import reconstruct
from scale.score import alerts
from scorecard import parents,read,table,roc_weights


def recompute(p,rows,score,routes):
    dev=rows[16:]
    pos=np.asarray([r["label"] for r in dev],bool)
    tiny=np.asarray([r["tiny"] for r in dev],bool)
    measures={}
    with np.load(parent_file(score,p+".npz")) as f:
        margins={k:margin(f[k+".s"])[16:len(rows)] for k in STATIC}
        q={k:f[k+".quality"][:,1] for k in STATIC}
    for k in KEYS:
        labels=[r.name for r in routes[k]]
        x=np.array([margins[a][i] for i,a in enumerate(labels)])
        data=np.array([q[a][i] for i,a in enumerate(labels)])
        flag=x>0
        m=alerts(x[tiny,None]>x[~pos],14)
        roc=roc_weights(x,np.flatnonzero(~pos))
        d=dict(micro=flag[tiny].sum(),tp=flag[pos].sum(),fp=flag[~pos].sum(),m14=m.mean(),
               roc05=roc[tiny].mean(),roc05_all=roc[pos].mean())
        for i,size in enumerate((512,2048)):
            for j,tag in enumerate(("joint","half","capture")):
                value=data[tiny,i,j]
                d[tag+str(size)]=(flag[tiny]@value)/(tiny.sum() if j==2 else 1.)
                d["m14_"+("hit","half","cover")[j]+str(size)]=m@value/len(value)
        measures[k]=d
    return measures


def work(k,v,r):
    u=v
    extra=0
    if k in DYNAMIC and not r.begin:
        extra=3136*32
        assert v["early"]==extra
        u=v|dict(early=0,dots=v["dots"]-extra)
    z=account(u,r)
    z["dots"]+=extra
    z["local_dots"]+=extra
    return z


def direct(p,raw,forced,target):
    """Reconstruct gates independently from the relevant order statistics."""
    stats=signals(raw)
    top=stats["max"]
    t4=np.sort(top[:16])[-4]
    sparse=np.sort(stats["area"][:16])[3]
    test=slice(16,None)
    main=top[test]>t4
    assert np.array_equal(np.random.default_rng(3708+P.index(p)).permutation(main),forced)
    predicates={"max4":main,"reverse":~main,"max1":top[test]>top[:16].max(),
                "area":stats["area"][test]<sparse,"tail":stats["tail"][test]>np.sort(stats["tail"][:16])[-4],
                "never":np.zeros_like(main),"always":np.ones_like(main),"shuffled":forced}
    for k,(pair,gate) in DYNAMIC.items():
        assert [PAIRS[pair][int(v)] for v in predicates[gate]]==target[k]
    return stats


def loads(logs):
    by=[]
    for k in KEYS:
        for p in (*P,"all"):
            a=[r for r in logs if r["arm"]==k and (p=="all" or r["product"]==p)]
            n=len(a)
            y=np.array([r["positive"] for r in a],bool)
            t=np.array([r["tiny"] for r in a],bool)
            h=np.array([r["large"] for r in a],bool)
            ms=np.array([[r["forward"],r["reverse"]] for r in a])
            by.append(dict(arm=k,product=p,n=n,large=h.sum(),large_normal=h[~y].sum(),large_pos=h[y].sum(),
                 large_tiny=h[t].sum(),large_ms=ms[h].mean() if h.any() else None,
                 small_ms=ms[~h].mean() if (~h).any() else None,mean_ms=ms.mean(),p95=np.percentile(ms,95)))
    table("loads.csv",by)
    table("count.csv",[v for v in by if v["product"]=="all"])


def main():
    run,score=parents()[:2]
    uuid,nobs=exclusive(run)
    info=read(run)
    assert info["keys"]==list(KEYS) and info["batch"]==1 and not info["probe"] and info["warm"]==10
    jobs={r:s for r,s in index(info["jobs"]).items() if r.name in STATIC}
    events=read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(events)==info["events"]==1072*len(KEYS)
    logs=[];items=[];hardware=[];measures={};off=0
    for p in P:
        expired()
        rows,h,g,refs=groups(p)
        dev=rows[16:]
        ids=[r["id"] for r in rows+h]
        refids=[r["id"] for r in refs]
        assert read(score,p+".json")["ids"]==ids and read(score,p+".json")["refs"]==refids
        meta=read(run,p+".json")
        assert meta["ids"]==ids[16:len(rows)] and meta["train"]==ids[:16] and meta["refs"]==refids
        raw=expected(p,info["early"],ids[:len(rows)])
        cut,forced,target=assignments(p,raw)
        assert cut==meta["cut"] and forced.tolist()==meta["forced"]
        stats=direct(p,raw,forced,target)
        baseline=truth(p,jobs,ids,refids)
        for k in STATIC:
            np.testing.assert_array_equal(meta["setup"][k],baseline[k][0][:16])
        outputs=reconstruct(p,run)
        cache={};seen=set()
        hardware.append(dict(product=p,unique_lists=len(outputs),resident_mib=meta["resident_mib"],
                  fit_ms=1000*meta["fit"]["seconds"],build_ms=1000*meta["build"]["seconds"]))
        def audit(k,v,i):
            r=target[k][i]
            assert v["route"]==r.name
            verify(v,baseline[r.name],i)
            j=i+16
            if k in DYNAMIC:
                assert v["prefix"]==sha(raw[j].tobytes()) and v["priority"]==stats["max"][j]
            else:
                assert v["prefix"] is None and v["priority"] is None
            value={"area":-stats["area"][j],"tail":stats["tail"][j]}.get(k)
            assert value==v["extra_stat"]
            return work(k,v,r)
        off,data=records(events,off,dev,KEYS,p,audit)
        for i,r in enumerate(dev):
            mask=fractions(r)
            for k in KEYS:
                rec=output(p,r,k,data[k,i],mask,outputs,cache,seen)
                label=target[k][i]
                rec["route"]=label.name
                rec["large"]=int(label!=LOW if k in DYNAMIC else False)
                logs.append(rec)
        assert seen==set(outputs)
        measures[p]=recompute(p,rows,score,target)
        items+=dev
        print(p,off,len(seen),flush=True)
    assert off==len(events)
    complexity(KEYS,logs)
    loads(logs)
    refs=("s588.b12","s672.b12","s784.b11","s784.b12",LOW.name,HIGH.name,"main","shuffled")
    results("DINO37h",run,info,uuid,nobs,items,logs,hardware,measures,refs,
             delivery="RGB to ordered positive int32[2048]. Single image, dynamic B3. See count.csv for selected large tails.")


if __name__=="__main__":
    main()
