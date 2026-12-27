"""D141. Actual bank bytes and hypothesis tests for a one-bit per-product choice."""
from collections import defaultdict
from pathlib import Path
import json
import sys

import numpy as np

import action_matrix as am
import allocation_value as av
import baseline_stress as bs
from carrier_source import tables_to_csv
from control import digest,get,lock,put,sha
from designs import write
import paired as p
import study as st


R,X,B,P = map(bs.ARMS.index,(bs.R,"ag_random_16","ag_random_16_s314159",am.P))
TIME = {"TA07":"","TA10":"reuse__"}
FIXED = {"R":R,"ag16":X,"P61":P}
METRICS = ("tiny_tp","tp","fp")
TABLES = ("products","plans","capacity","necessary","floor","signal","pairs","moves","replay")


def config(name="D141"):
    old = bs.config()
    return dict(name=name,kind="analysis",decision="records/D141.md",program="allocation_study.py",
        parents=[*old["parents"],"D120",*TIME],pred=old["pred"],timing=list(TIME),
        samples=["A","calibration","latency_A"],seed=42,resamples=2000,reserve_bytes=200_000_000,
        code=[*old["code"],"baseline_stress.py","product_ceiling.py","handoff_band.py","allocation_value.py",
              "test_allocation_value.py","records/D120.md","records/D135.md","records/TA06.md",
              "records/TA10.md","timing_schedule.py"],
        outputs=["summary.json",*(k+".csv" for k in TABLES)])


def sources(state):
    cfg=state["config"]
    assert cfg==config(state["name"])
    for i,t in enumerate(cfg["parents"]):
        root,f,status,_=st.info(t)
        assert root.name==state["parents"][i] and status["receipt"]==state["receipts"][t]
        if t=="D120":
            assert f["config"]==bs.config()
            assert all(state["receipts"][k]==v for k,v in f["receipts"].items())
            assert all(f["code"][k]==state["code"][k] for k in ("paired.py","baseline_stress.py","carrier_source.py"))
    rows,data,original,endpoints=bs.inputs(state)
    parts,calls=bs.measure(rows,data,original)
    num,den=bs.totals(parts)
    for i,ds in enumerate(am.DS):
        for j in (R,X,B,P):
            old=endpoints[ds,bs.ARMS[j]]
            for m,key in enumerate(bs.METRICS):
                got=p.interval(100*p.divide(num[i,:,j,m],den[i,:,m]))
                assert old["denominator"][key]==den[i,0,m] and old["numerator"][key]==num[i,0,j,m]
                assert all(abs(got[k]-old[key][k])<1e-8 for k in ("point","lo","hi","valid"))
    return rows,data,parts,calls


def timing(state,rows,data):
    roster=list(p.records([st.manifest("latency_A")]))
    pool={r["id"]:r for r in roster}
    index={s["id"]:j for j,s in enumerate(rows)}
    assert len(roster)==len(pool)==200
    assert all(sum(r["dataset"]==d for r in roster)==100 for d in am.DS)
    cost,records={},{}
    for tag,prefix in TIME.items():
        root,f,_,paths=st.info(tag)
        c=f["config"]
        assert c["pool"]=="latency_A" and c["health_policy"]=="paired-events-v1"
        assert f["samples"]["latency_A"]==state["samples"]["latency_A"]
        arms={prefix+"ag_random_16":X,prefix+"r94_11":R}
        assert c["quality"][prefix+"ag_random_16"]=="R03" and c["quality"][prefix+"r94_11"]=="R94"
        work=root/"attempt-001/shard-00"
        path=work/"setup.json"
        assert paths==[str(work/"timings.jsonl")]
        assert sha(path)==get(work/"done.json")["files"][str(path)]["sha256"]
        setup=get(path)
        for a,j in arms.items():
            lib=setup["library"][a]
            assert sum(v["resident_bytes"] for v in lib.values())==setup["resident_bytes"][a]
            for prod,m in lib.items():
                key=tuple(prod.split("/"))
                n=12 if key==("MVTec","toothbrush") else 32
                amount = min(n,16) if j==X else n
                features=amount*576*(3584+(0 if j==X else 3*1280))*2
                resident=features+(amount*4 if j==X else 8)
                assert (m["tensor_bytes"],m["resident_bytes"])==(features,resident)
                assert cost.setdefault((key,j),(features,resident))==(features,resident)
        used={}
        for r in p.records(paths):
            a=r["arm"]
            if a not in arms:
                continue
            sid=r["id"]
            s=rows[index[sid]]
            assert r["role"]==s["role"]==pool[sid]["role"]=="A"
            assert r["sha256"]==s["sha256"]==pool[sid]["sha256"]
            key=p.product(s)
            j=arms[a]
            assert key==p.product(pool[sid]) and (r["bank_bytes"],r["resident_bytes"])==cost[key,j]
            assert r["score"]==data[index[sid],j]==r["yes"]-r["no"]
            assert r["ms"]==(r["end_ns"]-r["start_ns"])/1e6 and r["ms"]>0
            k=(sid,j,r["pass_id"])
            assert k not in used
            used[k]=r["ms"]
        assert set(used)=={(sid,j,i) for sid in pool for j in (R,X) for i in (0,1)}
        records[tag]=used
    assert len(cost)==54
    return pool,cost,records


def replay(plans,pool,records):
    """Historical request re-indexing, never a timed run of the product switch."""
    out=[]
    for rule in sorted({v["rule"] for v in plans}):
        selected={v["dataset"]:json.loads(v["rich"]) for v in plans if v["rule"]==rule}
        assert set(selected)==set(am.DS)
        for tag,used in records.items():
            for ds in (*am.DS,"mixed"):
                x,y=[],[]
                for sid,s in pool.items():
                    if ds not in ("mixed",s["dataset"]):
                        continue
                    j=R if s["product"] in selected[s["dataset"]] else X
                    for i in (0,1):
                        x.append(used[sid,j,i])
                        y.append(used[sid,R,i])
                a,b=np.percentile(x,[50,95])
                u,v=np.percentile(y,[50,95])
                assert len(x)==(400 if ds=="mixed" else 200)
                out.append(dict(source=tag,dataset=ds,rule=rule,requests=len(x),
                    p50_ms=a,p95_ms=b,mean_ms=np.mean(x),relative_p50=a/u,relative_p95=b/v,
                    mean_saved_ms=np.mean(np.subtract(y,x)),status="offline_estimate"))
    return out


def turnover(ds,plan,index,rows,chosen,calls,expect):
    y=np.array([rows[i]["label"] for i in index],bool)
    t=np.array([rows[i]["tiny"] for i in index],bool)
    for metric,filter_ in zip(METRICS,(t,y,~y),strict=True):
        assert int(chosen[filter_].sum())==expect[metric]
        for ref,j in FIXED.items():
            correct=chosen[filter_]==y[filter_]
            old=calls[index,j][filter_]==y[filter_]
            yield dict(dataset=ds,rule=plan,metric=metric,reference=ref,n=int(filter_.sum()),
                       rescued=int((correct&~old).sum()),lost=int((~correct&old).sum()),
                       both_correct=int((correct&old).sum()),both_wrong=int((~correct&~old).sum()))


def compare(ds,parts,rows,calls,pool,cost,ranks,out):
    names=sorted(k for k in parts if k[0]==ds)
    n=len(names)
    assert n=={"VisA":12,"MVTec":15}[ds]
    index=np.concatenate([parts[k][2] for k in names])
    den=sum(parts[k][1] for k in names)
    all_num=np.stack([parts[k][0] for k in names],axis=1)
    totals=all_num.sum(axis=1)
    assert tuple(den[0][[2,1,0]])==am.COUNTS[ds] and (den>0).all()
    score=np.column_stack([ranks[k] for k in names])
    options=av.choices(score)
    products=[]
    for z,key in enumerate(names):
        ai=parts[key][2]
        nt,na,nn=map(int,parts[key][1][0])
        item=dict(dataset=ds,product=key[1],tiny=nt,normal=nn,positive=na,
                  timed=sum(rows[i]["id"] in pool for i in ai),discordance=score[0,z],
                  rich_draws=int((~options["unstable"][1:,z]).sum()),
                  reverse_rich_draws=int((~options["reverse"][1:,z]).sum()))
        for prefix,j in (("r",R),("x",X),("p",P)):
            for metric,q in zip(METRICS,all_num[0,z,j],strict=True):
                item[prefix+"_"+metric]=int(q)
            if j!=P:
                item[prefix+"_transfer"],item[prefix+"_bytes"]=cost[key,j]
        products.append(item)
    out["products"].extend(products)
    oracle,card,necessary,record,scope=av.subset(products,st.check_stop)
    out["capacity"].extend(card)
    out["necessary"].extend(necessary)
    limits=[int(max(totals[0,j,k] for j in (R,P))-2*den[0,k]//100) for k in (0,1)]
    limits.append(int(min(totals[0,j,2] for j in (R,P))+den[0,2]//100))
    floor=av.image_minimum(np.array([rows[i]["label"] for i in index],bool),
        np.array([rows[i]["tiny"] for i in index],bool),calls[index,R],calls[index,X],limits)
    out["floor"].append(dict(dataset=ds,n=len(index),min_tiny=limits[0],min_all=limits[1],
                             max_fp=limits[2],**floor))
    stats={k:totals[:,j] for k,j in FIXED.items()}
    controls=[]
    for rule,v in options.items():
        stats[rule]=np.where(v[:,:,None],all_num[:,:,X],all_num[:,:,R]).sum(1)
        item=record(av.key(v[0]),rule)
        assert np.array_equal(stats[rule][0],[item[k] for k in METRICS])
        controls.append(item)
    for r in oracle+controls+[record(0,"R"),record(2**n-1,"ag16")]:
        chosen=[calls[i,X if use else R] for key,use in zip(names,av.decode(r["mask"],n),strict=True)
                for i in parts[key][2]]
        out["moves"].extend(turnover(ds,r["rule"],index,rows,np.array(chosen),calls,r))
        out["plans"].append(r)
        if r["rule"]=="guard":
            assert floor["r_images"]<=r["r_images"]
    net=lambda v:v[:,1]-v[:,2]
    gain=net(stats["unstable"])-net(stats["reverse"])
    observed=int(net(stats["unstable"])[0])
    primary=next(r for r in controls if r["rule"]=="unstable")
    ok=[av.passes(a,b,c,d) for a,b,c,d in zip(stats["unstable"],stats["R"],stats["P61"],den,strict=True)]
    assert ok[0]==primary["guard"]
    out["signal"].append(dict(dataset=ds,r_products=n//2,choices=scope["n"],admissible=scope["passed"],
        net=observed,advantage=int(gain[0]),ties=int((scope["scores"]==observed).sum()),
        lower=int((scope["scores"]<observed).sum()),p95=scope["p95"],guard_draws=int(sum(ok[1:])),
        passes=bool(ok[0] and gain[0]>0 and observed>scope["p95"])))
    for a in options:
        for b in [*FIXED,"reverse"]:
            if a==b:
                continue
            for m,key in enumerate(bs.METRICS):
                value=100*p.divide(stats[a][:,m]-stats[b][:,m],den[:,m])
                out["pairs"].append(dict(dataset=ds,rule=a,reference=b,metric=key,**p.interval(value)))
            out["pairs"].append(dict(dataset=ds,rule=a,reference=b,metric="net_correct",
                **p.interval(net(stats[a])-net(stats[b]))))


def main(path):
    state=get(path)
    rows,data,parts,calls=sources(state)
    pool,cost,records=timing(state,rows,data)
    ranks={}
    rng=np.random.default_rng(np.random.SeedSequence(p.SEED).spawn(2)[1])
    for ds,k,ai,ci in am.grouped(rows):
        st.check_stop()
        assert np.array_equal(ai,parts[ds,k][2])
        w=p.weights([rows[i] for i in ci],rng)[0][:p.BASE]
        ranks[ds,k]=av.priorities(data[ci,X],data[ci,B],w)
    assert len(ranks)==27
    out=defaultdict(list)
    for ds in am.DS:
        compare(ds,parts,rows,calls,pool,cost,ranks,out)
    out["replay"]=replay(out["plans"],pool,records)
    assert set(out)==set(TABLES)
    dst=path.parent/"out"
    dst.mkdir()
    for name in TABLES:
        assert out[name]
        tables_to_csv(dst/(name+".csv"),out[name])
    put(dst/"summary.json",dict(sources=state["receipts"],samples=state["samples"],
          tables={k:len(out[k]) for k in TABLES},products=len(parts),subsets=2**12+2**15,
          seed=p.SEED,draws=p.REPS,inventory=digest(out["products"]),
          room=all(v["reduction"]>=.25 for v in out["plans"] if v["rule"]=="guard"),
          signal_passed=all(v["passes"] for v in out["signal"])),new=True)


if __name__=="__main__":
    if sys.argv[1:]==["prepare"]:
        write("D141",config())
    elif sys.argv[1]=="export":
        from reference_tables import Export
        with lock("timing",shared=True):
            tag=sys.argv[2]
            ex=Export(tag)
            src=ex.source(tag,"summary.json")
            for t in TABLES:
                rows=ex.source(tag,t+".csv")
                assert len(rows)==src["tables"][t]
                ex.add(t,rows)
            ex.end()
    else:
        main(Path(sys.argv[1]))
