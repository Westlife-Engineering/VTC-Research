"""DINO21d. Audit the paired DINO21c execution vs dense scores and positions."""
from collections import defaultdict
import numpy as np
from common import expired,parent_file,read_jsonl,save
from accelerated.verify import exclusive
from evidence.verify import groups
from flow.simulate import P,streams,measure,controls,SEED,REPS
from scorecard import read,parents,metric,dump_metrics,table
from smalltower.views import prior,reference,views,shuffle
from smalltower.view_audit import budget
from smalltower.paired_time import evaluate
from loadbound.live import plan
from loadbound.design import FIRST


def compare(agg):
    return [(a["arm"],b["arm"]) for a in agg for b in agg
           if a!=b and (a["arm"].endswith("sym5") or b["arm"]=="fixed")]


def audit(run,design,quality):
    info = read(run)
    assert info["prior"]==design and read(design)["quality"]==quality
    arms = plan(info.get("bridge",False))
    assert info["arms"]==list(arms) and info["warm"]==10 and info["batch"]==1
    uuid,samples = exclusive(run)
    events = read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(events)==info["total"]==(2*506+6*10)*len(arms)
    ref = reference({int(k):v for k,v in read(quality)["index"].items() if int(k) in (280,336,392,504,588,784)})
    offset = 0
    aligned = defaultdict(list)
    items,usage,product = [],[],[]
    for p in P:
        expired()
        rows,h,g,refs = groups(p)
        dev = rows[16:]
        n = len(dev)
        ids = [r["id"] for r in rows]
        items.extend(dev)
        source = read(design,p+".json")
        oracle = read(quality,p+".json")
        meta = read(run,p+".json")
        assert source["ids"]==meta["ids"]==ids==oracle["ids"][:len(rows)]
        assert meta["refs"]==[r["id"] for r in refs]
        records = oracle["records"]
        refdata = {v:prior(v,ref,ids) for v in views(arms)}
        for view,(raw,coords) in refdata.items():
            cfg = meta["fit"][view.name]
            fit = np.asarray(cfg["raw"])
            err = np.max(abs(raw[:16]-fit))
            assert err<2.e-6
            assert np.array_equal(cfg["mu"],fit.mean(0)) and np.array_equal(cfg["sd"],fit.std(0))
            assert np.array_equal(cfg["z"],((fit-fit.mean(0))/fit.std(0)).mean(1))
            usage.append(dict(product=p,view=view.name,fit_error=err,fit_s=cfg["setup"]["seconds"],
                build_s=cfg["build"]["seconds"] if cfg["build"] else 0,full_bytes=cfg["full_bytes"],
                tile_bytes=cfg["tile_bytes"],resident_mib=meta["resident_mib"],
                all_rules_s=meta["overhead"]["seconds"]))
        expected = {}
        for name,a in arms.items():
            key = ".".join(name.split(".")[:2])
            t,d,u = meta["rules"][key]
            if a.y is not None:
                original = source["states"][key]
                assert (d,u)==(original["d"],original["u"])
                x,y = (np.array(records[v.name]["scores"][:len(rows)]) for v in (a.x,a.y))
                z = np.clip((x+y)/2,x-d,x+u)
                np.testing.assert_allclose(z,original["score"],rtol=0,atol=1.e-12)
                assert abs(t-original["t"])<1.e-10
                request = (x-d<=t)&(t<x+u)
                assert np.flatnonzero(request).tolist()==original["call"]
                assert np.flatnonzero(z>t).tolist()==original["alarm"]
                if a.mode=="all":
                    request[:] = True
                if a.mode=="perm":
                    forced = shuffle(p,n,int(request[16:].sum()))
                    assert forced==meta["controls"][name]
                    request[16:] = forced
            else:
                x = z = np.array(records[a.x.name]["scores"][:len(rows)])
                request = np.zeros(len(rows),bool)
            assert abs(z[:16].max()-t)<1.e-4
            flag = np.where(request,z,x)>z[:16].max()
            expected[name] = flag,request,t,abs(z[:16].max()-t)
        start = 3*P.index(p)%len(arms)
        order = list(arms)[start:]+list(arms)[:start]
        kept = {}
        check = {}
        for phase in ("warm","forward","reverse"):
            seq = list(range(10 if phase=="warm" else n))
            if phase=="reverse":
                order.reverse()
                seq.reverse()
            for name in order:
                flag,use,t,_ = expected[name]
                a = arms[name]
                for i in seq:
                    e = events[offset]
                    offset += 1
                    assert (e["product"],e["arm"],e["phase"],e["index"],e["id"])==(p,name,phase,i,ids[16+i])
                    assert (e["alert"],e["called"])==(flag[i+16],use[i+16])
                    assert e["threshold"]==t and e["ms"]>0 and e["cpu_ms"]>=0
                    active = (a.x,a.y) if e["called"] else (a.x,)
                    budget(e,active)
                    err = 0.
                    for obs,v in zip(e["obs"],active,strict=True):
                        val,scores,where,q,r = obs
                        raw,coord = refdata[v]
                        err = max(err,float(np.max(abs(raw[16+i]-scores))))
                        assert coord[16+i].tolist()==where
                        cfg = meta["fit"][v.name]
                        assert abs(val-np.mean((np.array(scores)-cfg["mu"])/cfg["sd"]))<1.e-10
                    assert err<2.e-6
                    e["error"] = err
                    assert check.setdefault((name,i),e["obs"])==e["obs"]
                    if phase!="warm":
                        kept[name,i,phase] = e
        tiny = g["pos"][g["tiny"][g["pos"]]]-16
        for name,a in arms.items():
            v = [(kept[name,i,"forward"],kept[name,i,"reverse"]) for i in range(n)]
            aligned[name].extend(v)
            use = np.array([e["called"] for e,_ in v])
            flag = np.array([e["alert"] for e,_ in v])
            hit = np.where(use[tiny],records[(a.y or a.x).name]["pos_hits"],records[a.x.name]["pos_hits"])
            if a.mode=="need":
                assert source["states"][name]["hit"]==hit.tolist()
            ms = np.array([[e["ms"] for e in pair] for pair in v])
            neg,pos = g["neg"]-16,g["pos"]-16
            product.append(dict(product=p,arm=name,n=n,n_neg=len(neg),mean_ms=ms.mean(),p95_ms=np.percentile(ms,95),
                normal_ms=ms[neg].mean(),positive_ms=ms[pos].mean(),one_ms=.99*ms[neg].mean()+.01*ms[pos].mean(),
                five_ms=.95*ms[neg].mean()+.05*ms[pos].mean(),normal_rate=use[neg].mean(),
                fp=flag[neg].sum(),micro=flag[tiny].sum(),tp=flag[pos].sum(),calls=use.sum(),normal_calls=use[neg].sum(),
                hit=hit.sum(),alert_hit=(flag[tiny]&hit).sum(),cut_error=expected[name][3]))
    assert len(events)==offset and len(items)==len(set(x["id"] for x in items))==506
    return items,aligned,product,usage,uuid,samples,events


def sequence(events,bridge):
    controls()
    cases = {}
    ids = None
    for name in plan(bridge):
        items = [x for x in events if x["phase"]!="warm" and x["arm"]==name]
        ix = [(e["id"],e["phase"]) for e in items]
        if ids is None:
            ids = ix
        assert ix==ids and len(ix)==len(set(ix))==1012
        cases[name] = np.array([e["ms"] for e in items]),np.array([e["called"] for e in items])
    labels = {r["id"]:(P.index(p),int(r["label"])) for p in P for r in groups(p)[0][16:]}
    source,y = np.array([labels[i] for i,phase in ids]).T
    draws = streams(source,y)
    marg = []
    replicas = []
    for name,(ms,calls) in cases.items():
        expired()
        for (mix,block),seq in draws.items():
            if block not in ("log","random","1000"):
                continue
            for gap in (12.,14.,16.):
                allstats = measure(ms[seq],calls[seq],y[seq],"gap",gap)
                key = dict(arm=name,mix=mix,block=block,gap=gap)
                row = dict(**key,repeats=len(seq))
                for k in ("service","wait","p95_service","p95_response","over25","called"):
                    row[k] = allstats[k].mean()
                row["p05"],row["p95"] = np.percentile(allstats["p95_response"],[5,95])
                marg.append(row)
                replicas.extend(dict(**key,rep=i,**{k:v[i] for k,v in allstats.items()}) for i in range(len(seq)))
    table("fifo.csv",marg)
    table("repetitions.csv",replicas)


def main():
    run,design,quality = parents()[:3]
    items,aligned,product,usage,uuid,samples,events = audit(run,design,quality)
    macro,paired = evaluate(items,aligned,compare)
    for d in macro:
        q = [r for r in product if r["arm"]==d["arm"]]
        for k in ("micro","fp","tp","calls","normal_calls"):
            assert d[k]==sum(r[k] for r in q)
        for k in ("hit","alert_hit"):
            d[k] = sum(r[k] for r in q)
        for k in ("one_ms","five_ms","normal_ms","normal_rate"):
            d["max_"+k] = max(r[k] for r in q)
    for name,rows in (("macro",macro),("paired",paired),("product",product),("setup",usage)):
        table(name+".csv",rows)
    bridge = read(run).get("bridge",False)
    if bridge:
        prior_audit = parents()[3]
        old = read(prior_audit)
        assert old["uuid"]==uuid and old["design"]==design and old["quality"]==quality
        old_events = read_jsonl(parent_file(old["source"],"latency.jsonl"))
        lookup = {(r["id"],r["arm"],r["phase"]):r for r in old_events}
        pairs = []
        for e in events:
            if e["arm"]=="only336":
                continue
            orig = lookup[e["id"],e["arm"],e["phase"]]
            for key in ("obs","called","alert","threshold"):
                assert e[key]==orig[key]
            pairs.append(dict(id=e["id"],arm=e["arm"],phase=e["phase"],ms=e["ms"],old=orig["ms"]))
        assert len(pairs)==3*1072
        table("bridge.csv",pairs)
    sequence(events,bridge)
    dump_metrics([metric("DINO21d","six-dev",d["arm"],"mean_ms",d["mean_ms"],"ms","macro.csv") for d in macro])
    save("summary.json",dict(source=run,design=design,quality=quality,checks=len(events),n=506,uuid=uuid,samples=samples,
        scope="Loaded PIL to host alert and two peak IDs per tap. Paired forward/reverse times on each item. Fit and warmup separate.",
        pairs="4096 paired item resamples in product and label strata. Arms evaluated on same draws.",
        ctrl="All raw fit and emitted observations checked against DINO12a. Positions exact. Decisions and gates from DINO21a, fixed views also from DINO12b.",
        load="DINO19 finite FIFO simulation only. Order by same item and forward or reverse. Calls fixed.",
        seed=SEED,reps=REPS))
if __name__=="__main__":
    main()
