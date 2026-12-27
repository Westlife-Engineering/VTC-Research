"""DINO19a. Finite-horizon FIFO sensitivity using previously audited service traces."""
import csv
import sys

import numpy as np

from common import OUT, PRODUCTS, EXPAND, expired, parent_file, product_rows, read_jsonl, save, sha
from scorecard import parents, read, table

P = PRODUCTS+EXPAND
SEED, REPS = 191042,24
GAPS = (10.,11.,12.,13.,14.,16.,20.,25.)
RHO = (.65,.8,.9,.95)
ARMS = {
    "D10":{"g2":"D280.D784.r15.need","r10":"D280.D784.r10.need","fixed504":"D504",
          "fixed588":"D588","pair336":"D280.D336.mean.all"},
    "D12":{"g2":"280b12.784b12.r15.need","far":"280b12.784b12f.r15.need",
          "up588":"280b12.588b11_12.r15.need","fixed504":"504b12","fixed588":"588b12",
          "dual588":"588b11_12","pair336":"280b12.336b12.mean.all",
          "pair588":"280b11_12.588b11_12.mean.all"}
}


def inventory(source):
    run,audit = parents()[:2]
    summary = read(audit)
    assert summary["n"]==506 and summary["source"]==run
    macro = {r["arm"]:r for r in csv.DictReader(parent_file(audit,"macro.csv").open())}
    labels = {r["id"]:(i,r["label"]) for i,p in enumerate(P)
              for r in product_rows(p,"manifest" if p in PRODUCTS else "extension",roles=("dev",))["dev"]}
    assert len(labels)==506
    events = read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(events)==summary["checks"]
    arrays = {}
    order = None
    rows = []
    for key,name in ARMS[source].items():
        x = [r for r in events if r["arm"]==name and r["phase"]!="warm"]
        ids = [(r["id"],r["phase"]) for r in x]
        assert len(ids)==1012 and set(ids)=={(k,phase) for k in labels for phase in ("forward","reverse")}
        assert all(P[labels[r["id"]][0]]==r["product"] for r in x)
        if order is None:
            order = ids
        assert order==ids
        s = np.array([r["ms"] for r in x],dtype=float)
        called = np.array([r["called"] for r in x],bool)
        assert s.min()>0 and abs(s.mean()-float(macro[name]["mean_ms"]))<1.e-10
        assert abs(np.percentile(s,95)-float(macro[name]["p95_ms"]))<1.e-10
        arrays[key] = s,called
        rows.append(dict(source=source,arm=key,name=name,ms=s.mean(),sd=s.std(),p95=np.percentile(s,95),
                         called=called.mean(),gpu=summary["uuid"]))
    meta = np.array([labels[key] for key,phase in order])
    assert meta[:,1].sum()==550
    table("input.csv",rows)
    return arrays,meta[:,0],meta[:,1],sha(str(order).encode())


def streams(products,y):
    rng = np.random.default_rng(SEED)
    n = len(products)
    trace = np.arange(n)
    all_cases = {("dev","log"):trace[None],("dev","random"):np.stack([rng.permutation(n) for _ in range(REPS)])}
    for mix,k in (("one",10),("five",50)):
        bank = []
        for p in range(len(P)):
            a,b = (np.flatnonzero((products==p)&(y==label)) for label in (0,1))
            raw = np.concatenate([rng.choice(a,size=(REPS,1000-k)),rng.choice(b,size=(REPS,k))],axis=1)
            assert np.all(y[raw].sum(1)==k)
            bank.append(np.take_along_axis(raw,rng.random(raw.shape).argsort(1),axis=1))
        joined = np.hstack(bank)
        sorted_ids = np.sort(joined,axis=1)
        for block in (1,20,100,1000):
            grouped = joined.reshape(REPS,-1,block)
            choices = rng.random(grouped.shape[:2]).argsort(1)
            permuted = np.take_along_axis(grouped,choices[:,:,None],axis=1).reshape(REPS,-1)
            assert np.array_equal(np.sort(permuted,axis=1),sorted_ids)
            assert np.all(y[permuted].sum(1)==k*len(P))
            all_cases[mix,"random" if block==1 else str(block)] = permuted
    np.savez_compressed(OUT/"orders.npz",**{k+"_"+l:v.astype(np.uint16) for (k,l),v in all_cases.items()})
    return all_cases


def fifo(service,interval):
    # Work in ms. Prefix deficit minus running minimum equals Lindley wait.
    work = np.cumsum(service-interval[:,None],axis=1)
    prev = np.empty_like(work)
    prev[:,0] = 0.
    prev[:,1:] = work[:,:-1]
    waiting = prev-np.minimum.accumulate(prev,axis=1)
    completion = waiting+service
    assert np.all(waiting>=0)
    assert np.max(np.abs(waiting[:,1:]-np.maximum(0.,completion[:,:-1]-interval[:,None])))<1.e-7
    return waiting,completion


def controls():
    s = np.array([[5.,15.,5.,15.],[15.,15.,5.,5.],[10.,10.,10.,10.]])
    w,c = fifo(s,np.full(3,10.))
    np.testing.assert_array_equal(w,[[0,0,5,0],[0,5,10,5],[0,0,0,0]])
    assert np.array_equal(c,w+s)
    assert np.array_equal(fifo(s,np.full(3,50.))[0],np.zeros_like(w))


def measure(s,call,labels,kind,value):
    avg = s.mean(1)
    interval = np.full(len(avg),value) if kind=="gap" else avg/value
    w,r = fifo(s,interval)
    p95 = lambda x: np.percentile(x,95,axis=1)
    const_w = np.maximum(0.,avg-interval)[:,None]*np.arange(s.shape[1])
    slow = call.mean(1)
    d = dict(interval=interval,load=avg/interval,service=avg,p95_service=p95(s),sd=s.std(1),
        wait=w.mean(1),p95_wait=p95(w),response=r.mean(1),p95_response=p95(r),
        max_wait=w.max(1),end=np.maximum(0.,r[:,-1]-interval),
        over25=(r>25).mean(1),over50=(r>50).mean(1),
        over25_service=(s>25).mean(1),wait_only25=((s<=25)&(r>25)).mean(1),
        normal_wait=(w*(1-labels)).sum(1)/(1-labels).sum(1),
        positive_wait=(w*labels).sum(1)/labels.sum(1),
        const_response=const_w.mean(1)+avg,const_p95=p95(const_w)+avg,
        called=slow)
    if np.all((slow>0)&(slow<1)):
        d.update(skip_wait=(w*(~call)).sum(1)/(~call).sum(1),
                 skip_over25=((r>25)&~call).sum(1)/(~call).sum(1),
                 skip_over50=((r>50)&~call).sum(1)/(~call).sum(1),
                 call_wait=(w*call).sum(1)/call.sum(1))
    return d


def run(source):
    controls()
    arrays,products,labels,order_sha = inventory(source)
    order = streams(products,labels)
    records = []
    traces = []
    for name,(service,called) in arrays.items():
        expired()
        for (mix,block),seq in order.items():
            s,y,c = service[seq],labels[seq],called[seq]
            for kind,values in (("gap",GAPS),("load",RHO)):
                for val in values:
                    d = measure(s,c,y,kind,val)
                    meta = dict(source=source,arm=name,mix=mix,block=block,kind=kind,value=val,n=s.shape[1])
                    row = dict(**meta,reps=len(seq),**{k:v.mean() for k,v in d.items()})
                    row["overloaded"] = float((d["load"]>=1).mean())
                    for k in ("response","p95_response","over25","over50","end"):
                        row[k+"_lo"],row[k+"_hi"] = np.percentile(d[k],[5,95])
                    records.append(row)
                    traces.extend(dict(**meta,rep=j,**{k:v[j] for k,v in d.items()}) for j in range(len(seq)))
        print(name,len(records),flush=True)
    table("simulated.csv",records)
    table("replicates.csv",traces)
    save("summary.json",dict(source=source,index=ARMS[source],parents=parents(),seed=SEED,repeats=REPS,
         inputs=order_sha,arrivals=GAPS,loads=RHO,stream_count=len(traces),
         scope="Single FIFO finite horizon, no dropping, constant interarrival. No live serving measurement.",
         product_weights="Trace unchanged. Synthetic one/five percent within 1000 jobs per product.",
         carry="Workload left at the hypothetical next arrival after the final job.",
         quantile="Mean of per-replay p95. lo/hi are 5/95 percentiles over finite stream replays."))


if __name__=="__main__":
    run(sys.argv[1])
