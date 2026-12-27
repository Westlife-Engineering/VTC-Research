"""DINO19c. Attribution and overload bounds, reusing exactly the simulated input streams."""
import csv

import numpy as np

from common import PRODUCTS, expired, parent_file, product_rows, read_jsonl, save, sha
from flow.simulate import P, fifo
from scorecard import parents, read, table

MIX = {"one":.01,"five":.05}
BLOCKS = ("random","20","100","1000")
SETTINGS = (("gap",14.),("load",.8))


def load(source,old):
    meta = read(source)
    run = meta["parents"][0]
    raw = read_jsonl(parent_file(run,"latency.jsonl"))
    obs = {r["id"]:(i,r["label"]) for i,p in enumerate(P)
           for r in product_rows(p,"manifest" if p in PRODUCTS else "extension",roles=("dev",))["dev"]}
    previous = {(r["arm"],r["mix"],r["block"],r["kind"],float(r["value"])):r
              for r in csv.DictReader(parent_file(source,"simulated.csv").open())}
    with np.load(parent_file(source,"orders.npz"),allow_pickle=False) as draw:
        orders = {k:draw[k].astype(int) for k in draw.files}
    assert old is None or all(np.array_equal(orders[k],old[k]) for k in old)
    arms = {}
    for k,name in meta["index"].items():
        records = [v for v in raw if v["arm"]==name and v["phase"]!="warm"]
        key = [(r["id"],r["phase"]) for r in records]
        assert sha(str(key).encode())==meta["inputs"]
        a = np.array([r["ms"] for r in records])
        c = np.array([r["called"] for r in records],bool)
        if 0<c.mean()<1 or k in ("fixed588","pair336"):
            arms[k] = a,c
    ids = np.array([v[0] for v in key])
    p,y = np.array([obs[k] for k in ids]).T
    assert len(np.unique(ids))==506
    return meta["source"],arms,orders,previous,p,y,ids


def local(s,call,labels,pidx,ids,mix):
    out = []
    for j,p in enumerate(P):
        u,v = (np.flatnonzero((pidx==j)&(labels==label)) for label in (0,1))
        def weighted(x):
            return (1-mix)*x[u].mean()+mix*x[v].mean()
        normal,inverse = np.unique(ids[u],return_inverse=True)
        sums = np.bincount(inverse,weights=s[u])
        assert np.all(np.bincount(inverse)==2)
        expected = weighted(s)
        loo = (1-mix)*(s[u].sum()-sums)/(len(u)-2)+mix*s[v].mean()
        out.append(dict(product=p,n_normal=len(normal),n_positive=len(v)//2,service=expected,
               called=weighted(call),rate_normal=call[u].mean(),rate_positive=call[v].mean(),
               service_normal=s[u].mean(),service_positive=s[v].mean(),
               loo_min=loo.min(),loo_max=loo.max(),excess1000=max(0.,expected-14.)*1000))
    return out


def alternatives(s,c,p):
    avg = s.mean(1,keepdims=True)
    by_product = np.zeros_like(s)
    conditional = np.zeros_like(s)
    for j in range(len(P)):
        same = p==j
        assert np.all(same.sum(1)==1000)
        by_product += same*(s*same).sum(1,keepdims=True)/1000
    for flag in (True,False):
        use = c==flag
        conditional += use*(s*use).sum(1,keepdims=True)/np.maximum(use.sum(1,keepdims=True),1)
    alt = {"observed":s,"stage":conditional,"product":by_product,"center":s-by_product+avg}
    for v in alt.values():
        assert np.allclose(v.mean(1,keepdims=True),avg,atol=1.e-10,rtol=0) and v.min()>0
    return alt


def analyze(s,c,p,block,kind,value):
    gap = np.full(len(s),value) if kind=="gap" else s.mean(1)/value
    results = []
    for name,v in alternatives(s,c,p).items():
        w,r = fifo(v,gap)
        stat = dict(version=name,mean=v.mean(),mean_wait=w.mean(),mean_response=r.mean(),
                p95=np.percentile(r,95,axis=1).mean(),late25=(r>25).mean(),late50=(r>50).mean(),
                max_wait=w.max(1).mean(),service_sd=v.std(1).mean())
        if block=="1000":
            chunks = v.reshape(-1,1000)
            label = p.reshape(-1,1000)
            assert np.all(label==label[:,:1])
            intervals = np.repeat(gap,len(P))
            work = chunks.sum(1)-intervals*1000
            own,done = fifo(chunks,intervals)
            actual = w.reshape(-1,1000)
            assert np.all(actual>=own-1.e-7)
            next_job = np.maximum(0.,r.reshape(-1,1000)[:,-1]-intervals)
            assert np.all(next_job>=work-1.e-7)
            stat.update(overloaded=(work>1.e-8).mean(),block_debt=np.maximum(0.,work).reshape(len(s),-1).max(1).mean(),
                        isolated_wait=own.mean(),carry_wait=(actual-own).mean(),isolated_p95=np.percentile(done.reshape(s.shape),95,axis=1).mean())
        results.append(stat)
    return results


def main():
    order = None
    summaries,product,pressure = [],[],[]
    for job in parents():
        src,arms,order,old,p,y,ids = load(job,order)
        for arm,(ms,called) in arms.items():
            expired()
            for mix,rate in MIX.items():
                local_stats = local(ms,called,y,p,ids,rate)
                base = dict(source=src,arm=arm,mix=mix)
                product.extend(dict(**base,**d) for d in local_stats)
                for block in BLOCKS:
                    ix = order[mix+"_"+block]
                    s,c,prod = ms[ix],called[ix],p[ix]
                    for kind,value in SETTINGS:
                        panel = dict(**base,block=block,kind=kind,value=value)
                        rows = analyze(s,c,prod,block,kind,value)
                        ref = old[arm,mix,block,kind,value]
                        assert abs(float(ref["p95_response"])-rows[0]["p95"])<1.e-8
                        assert abs(float(ref["wait"])-rows[0]["mean_wait"])<1.e-8
                        summaries.extend(dict(**panel,**r) for r in rows)
                        if block=="1000":
                            g = np.full(len(s),14.) if kind=="gap" else s.mean(1)/value
                            w,r = fifo(s,g)
                            for j,name in enumerate(P):
                                choose = prod==j
                                own = s[choose].reshape(len(s),1000)
                                positive = np.maximum(0.,own.mean(1)-g)
                                pressure.append(dict(**panel,product=name,service=own.mean(),
                                   called=c[choose].mean(),prob_over=(positive>1.e-9).mean(),
                                   avg_debt=positive.mean()*1000,wait=w[choose].mean(),
                                   mean_resp=r[choose].mean(),p95=np.percentile(r[choose].reshape(len(s),1000),95,axis=1).mean()))
            print(src,arm,flush=True)
    table("factors.csv",summaries)
    table("local.csv",product)
    table("segments.csv",pressure)
    save("summary.json",dict(parents=parents(),replicas=24,diagnostic="Post-hoc service substitutions. Timing sequences and service means unchanged by construction except the individual service durations.",
         stage="Constant service time for each called versus skipped group, computed within each entire draw.",
         product="Replace service times by their within-product draw averages.",
         center="Shift each product to the draw mean, keep within-product fluctuations. All times positive.",
         lower="At next arrival after entire block, work >= max(0,sum(S)-1000*gap).",
         carry="Wait minus wait restarting at zero for each 1,000 requests. Not a deployable scheduling action."))


if __name__=="__main__":
    main()
