"""D32f. Rebuild every timing on a separate board including neighboring fixed services."""
import csv
import numpy as np
from common import expired,save,read_jsonl,parent_file
from scorecard import parents,read,table
from flow.simulate import fifo,P
from congestion.schedule import BASE,LOW,FIXED,match
from congestion.replay import outputs,measures,report,STREAMS,SEED
from congestion.switch import assign

EXTRA=("336b12.old.all","504b12.old.all","672b12.old.all")
ROUTES=(EXTRA[0],EXTRA[1],FIXED[1],EXTRA[2])


def rebuild(run,audit,freeze):
    keys=read(freeze,"order.json")["keys"]
    info=read(audit)
    assert info["source"]==run
    with parent_file(audit,"macro.csv").open() as f:
        measured={row["arm"]:float(row["mean_ms"]) for row in csv.DictReader(f)}
    with np.load(parent_file(freeze,"service.npz")) as f:
        data={k:f[k] for k in ("required","first","label","product","tiny","head","cut")}
    logs=read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(logs)==info["events"]
    prior=read_jsonl(parent_file(read(freeze)["run"],"latency.jsonl"))
    compare=("flag","ix","score","cut","first","head","required","center","side","called")
    for key in (BASE,*FIXED,*EXTRA):
        tag="shape50.need.VH" if key==BASE else key.replace(".old.all",".VH")
        rows=[v for v in logs if v["arm"]==tag and v["phase"]!="warm"]
        assert [[v["id"],v["phase"]] for v in rows]==keys
        if key not in EXTRA:
            old=[v for v in prior if v["arm"]==key and v["phase"]!="warm"]
            for a,b in zip(rows,old,strict=True):
                assert all(a.get(k)==b.get(k) for k in compare)
        for name in ("ms","flag"):
            data[key+"."+name]=np.array([v[name] for v in rows])
        assert abs(data[key+".ms"].mean()-measured[tag])<1.e-10
    return data


def paths(d,gap,noise,route):
    yield from outputs(d,gap,50.,noise)
    n=d["required"]
    for k in EXTRA:
        svc=d[k+".ms"]
        w,r=fifo(svc,np.full(len(svc),gap))
        z=np.zeros_like(n)
        yield k,svc,z,z,d[k+".flag"],w,r
    for k in ROUTES:
        old=d[BASE+".ms"]
        fixed=d[k+".ms"]
        pick,check=assign(old,fixed,gap)
        other=match(pick,np.ones_like(pick),d["product"],route)
        for label,selected in (("switch",pick),("switchPerm",other)):
            svc=np.where(selected,fixed,old)
            w,r=fifo(svc,np.full(len(svc),gap))
            if label=="switch":
                np.testing.assert_allclose(w,check,atol=1.e-7,rtol=0)
            yield label+k[:3],svc,n&~selected,np.zeros_like(n),np.where(selected,d[k+".flag"],d[BASE+".flag"]),w,r


def main():
    run,audit,freeze=parents()[:3]
    raw=rebuild(run,audit,freeze)
    summary=[];by=[];all_rows=[]
    with np.load(parent_file(read(freeze)["seq"],"orders.npz")) as orders:
        for j,k in enumerate(STREAMS):
            expired()
            ix=orders[k]
            d={a:v[ix] for a,v in raw.items()}
            noise=np.random.default_rng(SEED+j).random(ix.shape)
            route=np.random.default_rng(321700+j).random(ix.shape)
            for gap in (14.,12.,16.):
                for arm,*vals in paths(d,gap,noise,route):
                    key=dict(gap=gap,stream=k,arm=arm)
                    stats=measures(*vals,d,50.,np.ones_like(ix,bool))
                    summary.append(dict(**key,**report(stats)))
                    if k in ("one_1000","five_1000","dev_log"):
                        for p,product in enumerate(P):
                            v=measures(*vals,d,50.,d["product"]==p)
                            by.append(dict(**key,product=product,**report(v)))
                    for i in range(len(ix)):
                        all_rows.append(dict(**key,rep=i,**{name:v[i] for name,v in stats.items()}))
            print(k,len(summary),flush=True)
    for k,v in (("summary",summary),("by",by),("rep",all_rows)):
        table(k+".csv",v)
    save("summary.json",dict(run=run,source=freeze,uuid=read(audit)["uuid"],n=len(summary),cards=1))
if __name__=="__main__":
    main()
