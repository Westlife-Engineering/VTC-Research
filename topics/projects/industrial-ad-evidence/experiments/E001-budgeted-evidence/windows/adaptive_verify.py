"""L16. Validate routes and timings for every complete request, including warm-up."""
import numpy as np
from common import PRODUCTS,EXPAND,parent_file,read_jsonl
from scorecard import parents,read
from windows.adaptive import expected,scenario
from windows.verify_time import report_times


def main():
    alloc,small,other,*runs=parents()
    by={}
    checks=[]
    for run in runs:
        s=read(run)
        p=s["product"]
        assert p not in by
        meta=read(run,"config.json")
        assert meta["parent_run_ids"][:3]==[alloc,small,other]
        uuid=meta["hardware"]["uuid"]
        plan=read(run,"plan.json")
        obs=read(run,"occupancy.json")["samples"]
        assert s["exclusive"] and obs and all(not z["foreign"] and z["state"].split(",")[0]==uuid for z in obs)
        rows,cfg,truth,actions=expected(p,alloc,small,other)
        ids=[r["id"] for r in rows]
        base=read(alloc,p+".json")
        source={i:(z[0],u) for i,z,u in zip(base["ids"],base["raw"],base["outside"],strict=True)}
        arms,policy=scenario(read(alloc,p+".json"))
        assert plan["arms"]==arms and plan["cuts"]==cfg
        assert len(ids)==s["objects"] and ids==plan["query_ids"] and plan["warmup"]==10 and plan["batch"]==1
        logs=read_jsonl(parent_file(run,"latency.jsonl"))
        assert [(r["phase"],r["arm"],r["id"]) for r in logs]==[
            (phase,a,i) for phase in ("warmup","forward","reverse")
            for a in (arms[::-1] if phase=="reverse" else arms)
            for i in (ids[:10] if phase=="warmup" else ids[::-1] if phase=="reverse" else ids)]
        gate=[]; errors=[]
        for x in logs:
            a=x["arm"]
            i=x["id"]
            side=int(a.split("@")[1]) if "@" in a else 672
            n=(side//28)**2
            assert x["product"]==p and x["side"]==side and x["n"]==n
            assert x["references"]==8 and x["k"]==0 and x["lm_depth"]==0 and x["top"]==round(n/100)
            t=actions[a,i]
            assert x["action"]==t
            assert x["patch_blocks"]==(23*n*4 if side!=672 else 8*2304+15*(0,576,2304)[t])
            assert x["lookups"]==1+int(t>0 and a!="full")
            if a.startswith(policy):
                assert x["gate"]==actions[policy,i]
                r,u=source[i]
                gate.append(max(abs(r-x["risk"]),abs(u-x["outside"])))
            errors.append(abs(x["score"]-truth[a,i]))
        assert max(errors)<1e-10 and max(gate)<1e-10
        out=read(run,"actions.json")
        assert out["verified"]==len(logs) and out["gates"]==len(gate)
        profile={}
        for arm in arms:
            ms=np.array([r["ms"] for r in logs if r["arm"]==arm and r["phase"]!="warmup"])
            assert len(ms)==len(ids)*2 and np.isfinite(ms).all()
            assert s["arms"][arm]["mean_ms"]==ms.mean() and s["arms"][arm]["p95_ms"]==np.percentile(ms,95)
            profile[arm]=np.stack([ms[:len(ids)],ms[len(ids):][::-1]])
        hist=np.bincount([actions[policy,i] for i in ids],minlength=3)
        assert np.array_equal(hist,np.bincount([actions[policy+".swap",i] for i in ids],minlength=3))
        checks.append(dict(run=run,product=p,uuid=uuid,n=len(ids),checks=len(logs),exact=errors.count(0),
                           err=max(errors),observations=len(obs),gates=len(gate),gate_err=max(gate),
                           stop=int(hist[0]),local=int(hist[1]),full=int(hist[2])))
        by[p]=profile
    assert set(by)==set(PRODUCTS+EXPAND) and sum(r["n"] for r in checks)==506
    report_times(by,checks,policy,alloc)


if __name__=="__main__":
    main()
