"""T6e. Validate immutable input identities, byte equality, stage and service measurements."""
from collections import defaultdict
import numpy as np
from common import PRODUCTS,EXPAND,expired,parent_file,read_jsonl,save
from scorecard import parents,read,table
from timing import stat
from fastpixels import SIDES
from fastpixels.bench import METHODS,requests
from fastpixels.check import population


def device(run):
    uid=read(run,"config.json")["hardware"]["uuid"]
    items=read(run,"occupancy.json")["samples"]
    assert items and all(x["state"].split(",")[0]==uid and not x["foreign"] for x in items)
    sampled=np.array([[float(v) for v in item["state"].split(",")[1:]] for item in items])
    return dict(run=run,uuid=uid,samples=len(items),max_used_mib=float(sampled[:,0].max()),
                temp_max=float(sampled[:,2].max()),sm_median=float(np.median(sampled[:,3])))


def verify(rows,b,primary,repeated):
    first=read(primary,"checks.json")
    assert first==read(repeated,"checks.json") and len(first)==64
    assert all(r["gold"]==r["device"] and (r["cpu"] is None or r["cpu"]==r["gold"]) for r in first)
    environment=read(b,"environment.json")
    assert read(primary,"environment.json")==read(repeated,"environment.json")==environment
    events=read_jsonl(parent_file(b,"checks.jsonl"))
    assert len(events)==4048
    order=[(r["id"],s) for r in rows for s in SIDES]
    for e,(id_,s) in zip(events,order,strict=True):
        assert e["id"]==id_ and e["side"]==s and e["bytes"]==s*s*3
        for name in ("gpu","threads"):
            assert e["sha"]==e[name]["hash"] and e[name]["changed"]==e[name]["maximum"]==0
    results=[]
    for s in SIDES:
        coeff=environment["coeff"][str(s)]
        results.append(dict(side=s,n=len(rows),bytes=3*s*s*len(rows),gpu_changed=0,threads_changed=0,**coeff))
    table("equality.csv",results)
    return sum(r["bytes"] for r in results)


def components(rows,run):
    events=read_jsonl(parent_file(run,"parts.jsonl"))
    assert len(events)==read(run)["requests"]==1022*(len(SIDES)+3)
    i=0
    measured=defaultdict(list)
    for phase in ("warm","forward","reverse"):
        order=rows[:10] if phase=="warm" else rows if phase=="forward" else rows[::-1]
        for row in order:
            keys=[(k,1024) for k in ("pack","upload","current")]
            keys.extend(("resize",s) for s in (SIDES if phase!="reverse" else SIDES[::-1]))
            for name,s in keys:
                e=events[i]
                i+=1
                assert (e["phase"],e["id"],e["product"],e["name"],e["side"])==(phase,row["id"],row["product"],name,s)
                assert e["ms"]>0 and e["cpu_ms"]>0
                if name=="resize":
                    assert e["event_ms"]>0
                if phase!="warm":
                    measured[name,s].append(e)
    data=[]
    for (name,s),items in measured.items():
        assert len(items)==1012
        data.append(dict(name=name,side=s,**stat([e["ms"] for e in items]),
                         cpu_ms=np.mean([e["cpu_ms"] for e in items]),
                         event_ms=np.mean([e["event_ms"] for e in items]) if name=="resize" else ""))
    table("parts.csv",data)


def service(rows,run):
    events=read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(events)==read(run)["calls"]==1072*3*8
    q={}
    i=0
    for p in PRODUCTS+EXPAND:
        samples=[x for x in rows if x["product"]==p]
        for phase in ("warm","forward","reverse"):
            for j,s,k in requests(len(samples),phase):
                e=events[i]
                i+=1
                assert (e["phase"],e["id"],e["product"],e["side"],e["method"])==(phase,samples[j]["id"],p,s,k)
                assert e["ms"]>0 and e["cpu_ms"]>0 and 0<e["peak_mib"]<=e["reserved_mib"]<12288
                ix=phase,e["id"],s,k
                assert ix not in q
                q[ix]=e
    assert len(q)==len(events)==i
    groups=defaultdict(list)
    for j,r in enumerate(rows):
        groups[r["product"],r["label"],bool(r["tiny"])].append(j)
    rng=np.random.default_rng(704)
    draws=np.hstack([rng.choice(v,(4096,len(v))) for v in groups.values()])
    all_rows=[]; products=[]; paired=[]
    tags=np.array([r["product"] for r in rows])
    for s in SIDES:
        series={}
        boot={}
        costs={}
        for k in METHODS:
            expired()
            def field(col):
                return np.array([[q[h,r["id"],s,k][col] for h in ("forward","reverse")] for r in rows])
            ms=series[k]=field("ms")
            cpu=costs[k]=field("cpu_ms")
            boot[k]=ms.mean(1)[draws].mean(1),np.percentile(ms[draws],95,axis=(1,2))
            for p in ("all",*PRODUCTS,*EXPAND):
                mask=tags==p if p!="all" else np.ones(len(rows),bool)
                v=ms[mask]
                item=dict(side=s,method=k,product=p,objects=mask.sum(),**stat(v.ravel()),cpu_ms=cpu[mask].mean(),
                          forward=v[:,0].mean(),reverse=v[:,1].mean())
                if p=="all":
                    warm=[e for e in events if e["phase"]=="warm" and e["side"]==s and e["method"]==k]
                    assert len(warm)==60
                    all_rows.append(dict(**item,warm_ms=sum(e["ms"] for e in warm),peak_mib=field("peak_mib").max(),
                                         reserve_mib=field("reserved_mib").max()))
                else:
                    products.append(item)
        for base in METHODS[:2]:
            x,y=series["GPU"],series[base]
            savings=y-x
            lo,hi=np.quantile(boot[base][0]-boot["GPU"][0],[.025,.975])
            a,b=np.quantile(boot[base][1]-boot["GPU"][1],[.025,.975])
            paired.append(dict(side=s,base=base,n=len(rows),speedup=y.mean()/x.mean(),
                               saving=savings.mean(),lo=lo,hi=hi,p95=np.percentile(y,95)-np.percentile(x,95),lo95=a,hi95=b,
                               forward=savings[:,0].mean(),reverse=savings[:,1].mean(),faster=(savings.mean(1)>0).sum(),
                               cpu_saving=(costs[base]-costs["GPU"]).mean()))
    table("all.csv",all_rows)
    table("products.csv",products)
    table("paired.csv",paired)


def main():
    a,a2,b,c,d,*other=parents()
    rows=population()
    assert read(c)["source"]==read(d)["source"]==b
    assert read(a)["checks"]==read(a2)["checks"]==64
    table("devices.csv",[device(run) for run in (a,a2,b,c,d)])
    total=verify(rows,b,a,a2)
    components(rows,d)
    service(rows,c)
    save("summary.json",dict(sources=[a,a2,b,c,d],pixel_bytes=total,n=len(rows),changed=0,
                             sizes=SIDES,requests=read(c)["calls"],diagnostic=read(d)["requests"]))


if __name__=="__main__":
    main()
