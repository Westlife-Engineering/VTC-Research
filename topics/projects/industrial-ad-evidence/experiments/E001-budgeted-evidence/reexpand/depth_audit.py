"""Reconcile the exact peaks, positive delivery and counted search costs of D64, D62, D67 and D68."""
import csv
import sys
import numpy as np
from accelerated.verify import exclusive
from common import expired,parent_file,read_jsonl
from contrast.score import P
from evidence.verify import groups
from reexpand.audit import account,complexity,fractions,output
from reexpand.service import verify
from reservoir.audit_live import records,results
from reviewpath.audit import reconstruct
from scorecard import parents,read


def metrics(jobs,keys):
    out={p:{} for p in P}
    for job,renames in jobs:
        with parent_file(job,"by.csv").open() as f:
            for r in csv.DictReader(f):
                k=renames.get(r["arm"],r["arm"])
                if k not in keys or int(r["fold"])!=0:
                    continue
                d={name:float(r[name]) for name in ("m14","m14_half","m14_cover","win","roc05","roc05_half")}
                for a,b in (("T_micro","micro"),("T_fp","fp"),("T_half2048","half2048"),("T_hit2048","joint2048"),
                            ("T_tp","tp"),("T_half512","half512")):
                    d[b]=float(r[a])
                assert out[r["product"]].setdefault(k,d)==d
    assert all(sorted(d)==sorted(keys) for d in out.values())
    return out


def main():
    run,base=parents()[:2]
    uuid,nobs=exclusive(run)
    info=read(run)
    if sys.argv[1]=="gallery":
        from reexpand.gallery_live import plan,dense,check,name,same,BANKS
        from reexpand.native_price import replay
        tag="DINO74e"
        native=parents()[2]
        cfg=read(base)
        assert cfg["jobs"][-1]==native
        j=read(native)["jobs"]
        assert info["jobs"]==[cfg["jobs"][0],read(cfg["jobs"][0])["jobs"][1],j[6],j[3],j[5]]
        scores=[(base,{}),(native,{})]
        controls=["s672.b11",same("M392",(11,)),same("M392",(10,11)),same("M392",(11,12)),
                  name("HL",(11,)),name("HL",(10,11)),name("HL",(11,12))]
    elif sys.argv[1]=="native":
        from reexpand.native_live import plan,dense,check
        from reexpand.native_price import replay
        tag="DINO77d"
        cost=read(parents()[2])
        assert cost["source"]==run and cost["uuid"]==uuid
        assert info["jobs"]==read(base)["jobs"][:7]
        scores=[(base,{})]
        controls=["b11","map.10.11","map.11.12","s672.b11","s784.b11"]
    elif sys.argv[1]=="exit":
        from reexpand.exit_live import plan,dense
        tag="DINO64c"
        jobs=read(base)["jobs"]
        assert info["jobs"]==[jobs[i] for i in (0,8,16,24,25)]
        check=account
        scores=[(base,{})]
        controls=["s588.b12","s672.b11","s784.b11","s784.b10"]+[
            f"s784.b{d}.l3-{d}.n{k}.mean.none.aligned" for d in (10,11) for k in (196,392)]
    elif sys.argv[1]=="timing":
        from reexpand.time_live import plan,dense,check,CONTROLS
        tag="DINO67e"
        old=parents()[2]
        cfg=read(base)
        expected=[cfg["jobs"][0],cfg["olds"][0],read(cfg["jobs"][0])["source"]]
        assert expected==info["jobs"] and read(read(old)["bases"][0])["job"]==expected[2]
        scores=[(base,{}),(old,{})]
        controls=CONTROLS
    elif sys.argv[1]=="progressive":
        from reexpand.progressive_live import plan,dense,check,CONTROLS
        tag="DINO68c"
        cfg=read(base)
        expected=[cfg["jobs"][0],read(cfg["jobs"][0])["source"],
                  read(cfg["native"])["jobs"][24],read(cfg["plain"][0])["job"]]
        assert expected==info["jobs"]
        scores=[(base,{})]
        controls=CONTROLS
    else:
        assert sys.argv[1]=="blend"
        from reexpand.blend_live import plan,dense,check,rename,CONTROLS
        tag="DINO62e"
        old,shared=parents()[2:4]
        assert read(base)["job"]==info["jobs"][0]
        assert info["jobs"][1:3]==[read(old)["jobs"][i] for i in (0,24)]
        assert read(shared)["jobs"][0]==info["jobs"][3] and read(shared)["prior"][0]==base
        scores=[(base,rename()),(old,{}),(shared,{})]
        controls=CONTROLS
    choices=plan(info["jobs"])
    routes={r.name:r for r in choices}
    keys=list(routes)
    assert keys==info["keys"] and not info["probe"] and info["batch"]==1 and info["warm"]==10
    assert set(controls)<=set(keys) and len(keys)==len(choices)
    events=read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(events)==info["events"]==1072*len(keys)
    reference=metrics(scores,keys)
    off=0
    logs=[];items=[];hardware=[]
    for p in P:
        expired()
        rows,h,_,refs=groups(p)
        dev=rows[16:]
        ids=[r["id"] for r in rows+h]
        refids=[r["id"] for r in refs]
        expected=dense(p,choices,ids,refids)
        meta=read(run,p+".json")
        assert meta["train"]==ids[:16] and meta["refs"]==refids and meta["ids"]==ids[16:len(rows)]
        outputs=reconstruct(p,run)
        cache={};seen=set()
        for k in keys:
            np.testing.assert_array_equal(meta["setup"][k],expected[k][0][:16])
        hardware.append(dict(product=p,unique_lists=len(outputs),resident_mib=meta["resident_mib"],
                    fit_ms=1000*meta["fit"]["seconds"],build_ms=1000*meta["build"]["seconds"]))
        def audit(k,v,i):
            verify(v,expected[k],i)
            return check(v,routes[k])
        if sys.argv[1] in ("native","gallery"):
            ordered=replay(events,off,dev,keys,p)
            count,data=records(ordered,0,dev,keys,p,audit)
            off+=count
        else:
            off,data=records(events,off,dev,keys,p,audit)
        for i,r in enumerate(dev):
            mask=fractions(r)
            for k in keys:
                logs.append(output(p,r,k,data[k,i],mask,outputs,cache,seen))
        assert seen==set(outputs)
        items+=dev
        print(p,off,len(seen),flush=True)
    assert off==len(events)
    complexity(keys,logs)
    results(tag,run,info,uuid,nobs,items,logs,hardware,reference,controls,
            delivery="Positive ordered 2048 delivery using T16. Searches counted separately for each field.")


if __name__=="__main__":
    main()
