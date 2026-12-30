"""Audit T8 at the exact request boundary and link each timed arm to accepted decisions."""
import argparse
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_cascade_check as c
from . import inc_hot as h
from .config import digest,load_pilot
from .inc_account import table
from .inc_fuse import cohort,read
from .inc_stats import bootstrap
from .runlog import write_json


def lookup(root,manifest,ids,pairs,hashes):
    """Re-read all original native generations for the requested subset only."""
    proof=c.load(root/"summary/short/audit.json",hashes)
    assert proof["manifest"]==manifest and proof["n"]==len(pairs)
    old={}
    for path,meta in proof["shards"].items():
        file=Path(path)
        assert file.resolve().is_relative_to(root/"work")
        assert file.parents[2].name in ("core01","control01")
        hashes[path]=digest(file)
        assert hashes[path]==meta["sha256"]
        for line in file.open("rb"):
            if b'::location' in line:
                continue
            r=json.loads(line)
            pid,question,kind,s=r["pair_id"],r["view_id"],r["kind"],r["support"]
            if pid not in ids:
                continue
            assert r["status"]=="passed" and r["variant"]==("base" if s=="R1" else "r2")
            assert r["arm"] in h.INPUT.values() and kind in ("binary","type")
            assert pairs[pid][r["role"]]["view_id"]==question
            assert pairs[pid]["support"][s]==r["selection"]["support_view_id"]
            assert r["answer"]["decode_ok"]
            key=s,question,r["arm"],kind
            assert key not in old
            old[key]=dict(answer=expected(r),rows=r["selection"]["row_hashes"],
                          positions=r["selection"]["pos_sha256"])
    assert len(old)==len(ids)*2*2*2*len(set(h.INPUT.values()))
    return old


def expected(r):
    a=r["answer"]
    return dict(ids=a["ids"],text=a["text"],scores=r["scores"],length=r["input"]["length"],
                tie=a["bf16_tie"],library=a["library_token"],stop=a["stop"])


def expected_controls(root,pairs,manifest,ids,hashes):
    controls={}
    for name in ("cascade-outcomes","guard-band"):
        path=root/"summary"/name
        meta=c.load(path/"audit.json",hashes)
        assert meta["manifest"]==manifest
        raw=read(path/"cases.csv",hashes)
        assert c.sha(raw)==meta["sha"]["cases.csv"]
        for row in csv.DictReader(raw.decode().splitlines()):
            a,p,s=row["arm"],row["pair_id"],row["support"]
            if name=="guard-band" and (a!="guard" or row["target"]!="10"):
                continue
            if a not in h.WIDTH or p not in ids:
                continue
            assert (s,p,a) not in controls and row["product"]==pairs[p]["product"]
            controls[s,p,a]=row
    assert len(controls)==2*len(ids)*len(h.WIDTH)
    return controls


def baseline(root,manifest,ids,hashes):
    refs={}
    pixels={}
    for folder,part,s,files,cmd in c.jobs(root,"cascade01",manifest,hashes,"e002.inc_cascade"):
        f=folder/"answers/cascade.jsonl"
        hashes[str(f)]=digest(f)
        last=json.loads(read(folder/"logs/timing.jsonl",hashes).splitlines()[-1])
        assert last["status"]=="passed" and last["notes"]["answers_sha"]==hashes[str(f)]
        for line in f.open("rb"):
            z=json.loads(line)
            if z["pair_id"] not in ids:
                continue
            assert z["pair_id"] in part and z["support"]==s
            view,rid=z["view_id"],z["support_view"]
            assert (s,view) not in pixels
            pixels[s,view]=z["pixels_sha256"]
            info=z["reference"]
            val=dict(hashes=info["hashes"],bytes=info["bytes"],pixels=info["pixels_sha256"])
            assert refs.setdefault((s,rid),val)==val
    assert len(pixels)==4*len(ids)
    return refs,pixels


def certify(z,old,control,signals,side,s,view,pid):
    """No labels are used to decide the path. Compare every emitted token to the natural input."""
    arm=z["arm"]
    expected=control[s,pid,arm]
    key=side.lower()
    d=z["response"]
    assert d["g"]==float(signals[s,pid,"g16"][key])
    alert=bool(int(expected["hit" if side=="V" else "fp"]))
    assert d["alarm"] is alert and d["depth"]==int(expected[side+"_blocks"])
    choices=[signals[s,pid,k][key+"_loc"] for k in h.ORDER]
    assert d["quadrant"]==(max(choices,key=choices.count) if alert else None)
    counter=Counter()
    for kind in ("binary","type"):
        req=bool(int(expected[side+"_"+kind]))
        assert (d[kind] is not None)==req and (kind in d["positions"])==req
        if req:
            base=old[s,view,h.INPUT[arm],kind]
            assert d[kind]==base["answer"], (arm,view,s,kind,d[kind],base["answer"])
            assert d["row_hashes"]==base["rows"] and d["positions"][kind]==base["positions"]
            counter.update({kind:1,"visual":h.WIDTH[arm],"input":d[kind]["length"],
                            "tokens":len(d[kind]["ids"]),"ties":int(d[kind]["tie"]),
                            "changed":int(d[kind]["library"]!=d[kind]["ids"][0])})
    assert counter["visual"]==int(expected[side+"_visual"])
    assert bool(d["row_hashes"])==(d["depth"]==32)
    return dict(**{k:counter[k] for k in ("visual","input","tokens","ties","changed","type","binary")},
                blocks=d["depth"],alarm=int(alert),early=int(d["depth"]==16),
                joint=expected["joint"] if side=="V" else "",wrong=expected["n_type_wrong"] if side=="N" else "")


def assignments(root,stage,hashes):
    """Reject interrupted or unobserved timing sessions, even if answers match."""
    path=root/f"logs/{stage}-dispatch.log"
    events=list(map(json.loads,read(path,hashes).splitlines()))
    assert events[0]["event"]=="wave" and events[-1]["event"]=="wave-end"
    assert events[0]["stage"]==events[-1]["stage"]==stage
    assert not events[-1]["errors"] and not events[-1]["missing"]
    assert events[-2]["event"]=="verified-holds" and events[-2]["complete"]
    starts={}
    ended=set()
    for d in events:
        assert d["event"]!="sample-error"
        if d["event"]=="start":
            assert d["stage"]==stage and d["name"] not in starts
            starts[d["name"]]=(d["attempt"],d["card"],d["uuid"])
        if d["event"]=="end":
            assert d["passed"] and d["code"]==0 and d["stage"]==stage
            assert d["name"] not in ended and starts[d["name"]][1]==d["card"]
            ended.add(d["name"])
    assert ended==starts.keys() and len(ended)==events[0]["jobs"]
    return starts


def validate(root,stage,hashes):
    starts=assignments(root,stage,hashes)
    p,chosen=h.version(root)
    ids=set(chosen)
    pairs,groups,manifest=cohort(root/"dataset/data",hashes)
    assert ids<=pairs.keys()
    old=lookup(root,manifest,ids,pairs,hashes)
    controls=expected_controls(root,pairs,manifest,ids,hashes)
    refs,pixels=baseline(root,manifest,ids,hashes)
    frozen,_,_,signals,_,_=c.controls(root,pairs,groups,manifest,hashes,root/"summary/exit")
    rules={s:h.calibrate(frozen,pairs,s) for s in c.SUPPORTS}
    seen=set()
    samples,timings,hardware=[],[],[]
    for folder,part,s,files,cmd in c.jobs(root,stage,manifest,hashes,"e002.inc_hot"):
        assert set(part)<=ids and str(frozen)==cmd[cmd.index("--frozen")+1]
        proof=folder/"provenance/hot.json"
        meta=c.load(proof,hashes)
        worker=c.load(folder/"logs/latest.json",hashes)
        assert meta["module"]==files["e002/inc_hot.py"]==digest(h.__file__)
        assert meta["protocol"]==h.PROTOCOL and meta["model"]==load_pilot()["revisions"]["qwen"]
        assert meta["manifest"]==manifest and meta["pairs"]==digest(folder/"pairs.json") and meta["support"]==s
        assert meta["pid"]==worker["pid"] and meta["source"]==str(root/"dataset") and meta["frozen"]==str(frozen)
        assert starts.pop(folder.name)==(worker["attempt"],worker["gpu"],worker["uuid"])
        assert meta["rules"]==rules[s] and meta["gpu"]==worker["uuid"]
        assert meta["backend"]=="sdpa" and meta["dtype"]=="bfloat16" and meta["batch"]==1
        assert worker["passed"] and worker["samples"] and worker["seen"] and worker["peak_mib"]>10000
        assert "3090" in meta["gpu_name"] and meta["torch"]=="2.4.1+cu121"
        assert len(meta["warmups"])==(p["warm"]+1)*len(h.WIDTH)
        assert set(x["arm"] for x in meta["warmups"] if x["forced"] and x["type"] and x["binary"])==set(h.WIDTH)
        assert Counter(x["arm"] for x in meta["warmups"] if not x["forced"])=={a:p["warm"] for a in h.WIDTH}
        prep=meta["references"]
        assert set(prep)=={pairs[i]["support"][s] for i in part}
        for rid,x in prep.items():
            assert x["ns"]>0 and refs[s,rid]=={k:v for k,v in x.items() if k!="ns"}
        raw=read(folder/"answers/hot.jsonl",hashes)
        final=json.loads(read(folder/"logs/timing.jsonl",hashes).splitlines()[-1])
        assert final["status"]=="passed" and final["notes"]["sha"]==c.sha(raw)
        assert final["counts"]["executions"]==len(part)*2*len(h.WIDTH)*p["repeats"]
        hardware.append(dict(worker=folder.name,support=s,uuid=worker["uuid"],gpu=worker["gpu"],
                   samples=worker["samples"],sampled_mib=worker["peak_mib"],peak_mib=final["peak_alloc_mib"],
                   peak_reserved_mib=final["peak_reserved_mib"],references=len(prep),
                   total_ref_ms=sum(x["ns"] for x in prep.values())/1e6,
                   bytes=sum(x["bytes"] for x in prep.values()),warmups=len(meta["warmups"]),
                   calls=final["counts"]["executions"]))
        prev=0
        for line in raw.splitlines():
            x=json.loads(line)
            pid,view=x["pid"],x["view"]
            assert x["fingerprint"]==hashes[str(proof)] and x["status"]=="passed" and x["key"]==[s,view]
            assert x["pixels"]==pixels[s,view] and pid in part and x["rid"]==pairs[pid]["support"][s]
            assert (s,view) not in seen
            seen.add((s,view))
            base=pairs[pid]
            role,=[side for side in c.SIDES if base[side]["view_id"]==view]
            side=c.SIDES[role].upper()
            common=dict(worker=folder.name,gpu=worker["gpu"],support=s,pair_id=pid,role=side,
                        product=base["product"],batch=base["batch"])
            times=defaultdict(list)
            accepted={}
            assert len(x["seq"])==len(h.WIDTH)*p["repeats"]
            for j,z in enumerate(x["seq"]):
                arm=z["arm"]
                rep,pos=divmod(j,len(h.WIDTH))
                assert z["rep"]==rep and z["index"]==pos
                assert h.order(view,s,rep,p["arms"])[pos]==arm
                assert z["start"]>=prev and z["elapsed"]>0
                prev=z["start"]+z["elapsed"]
                value=certify(z,old,controls,signals,side,s,view,pid)
                assert accepted.setdefault(arm,value)==value
                ms=z["elapsed"]/1e6
                times[arm].append(ms)
                timings.append(dict(**common,arm=arm,rep=rep,index=pos,ms=ms))
            for arm,values in times.items():
                assert len(values)==3
                samples.append(dict(**common,arm=arm,**accepted[arm],ms=float(np.median(values)),mean_ms=np.mean(values)))
    assert not starts
    assert seen=={(s,pairs[pid][role]["view_id"]) for s in c.SUPPORTS for role in c.SIDES for pid in ids}
    assert len(samples)==len(seen)*len(h.WIDTH) and len(timings)==3*len(samples)
    return manifest,samples,timings,hardware


def point(subset):
    x=np.asarray([r["ms"] for r in subset])
    answer=dict(n=len(x),mean=np.mean(x),p05=np.quantile(x,.05),q25=np.quantile(x,.25),
                p50=np.median(x),q75=np.quantile(x,.75),p95=np.quantile(x,.95),
                average_all_repeats=np.mean([r["mean_ms"] for r in subset]),min=x.min(),max=x.max())
    for k in ("blocks","input","tokens","binary","type","visual","early","ties","changed"):
        answer[k]=sum(r[k] for r in subset)
    for metric,role,key in (("hits","V","alarm"),("misses","V","alarm"),("fp","N","alarm"),
                            ("joint","V","joint"),("wrong","N","wrong")):
        vals=[int(r[key]) for r in subset if r["role"]==role and r[key]!=""]
        answer[metric+"_n"]=len(vals)
        answer[metric]=sum(vals) if metric!="misses" else len(vals)-sum(vals)
    return answer


def intervals(x,inv,weights):
    """Quantile after drawing whole products. Linear interpolation at the empirical percentile."""
    idx=np.argsort(x)
    z=x[idx]
    counts=np.cumsum(weights[:,inv[idx]],axis=1,dtype=np.int32)
    n=counts[:,-1]
    assert np.all(n>0)
    pos=.95*(n-1)
    k=pos.astype(np.int32)
    lo=(counts<=k[:,None]).sum(1)
    hi=(counts<=np.ceil(pos).astype(np.int32)[:,None]).sum(1)
    p95=z[lo]+(pos-k)*(z[hi]-z[lo])
    assert np.isclose(p95[0],np.quantile(x,.95))
    return weights@np.bincount(inv,weights=x,minlength=weights.shape[1])/n,p95


def aggregate(samples,timings):
    main,ci,strata,reps=[],[],[],[]
    for sup in (*c.SUPPORTS,"both"):
        by=defaultdict(dict)
        for row in samples:
            if sup!="both" and row["support"]!=sup:
                continue
            k=row["support"],row["pair_id"],row["role"]
            assert k not in by[row["arm"]]
            by[row["arm"]][k]=row
        assert set(by)==set(h.WIDTH)
        for side in ("all","V","N"):
            keys=sorted(k for k in by["all28"] if side=="all" or k[-1]==side)
            products,inv=np.unique([by["all28"][k]["product"] for k in keys],return_inverse=True)
            assert len(products)==18
            w=bootstrap(18,4000,42)
            raw={}
            est={}
            for arm in h.WIDTH:
                data=[by[arm][k] for k in keys]
                assert [by["all28"][k]["gpu"] for k in keys]==[u["gpu"] for u in data]
                main.append(dict(support=sup,role=side,arm=arm,**point(data)))
                raw[arm]=np.array([u["ms"] for u in data])
                est[arm]=intervals(raw[arm],inv,w)
                if sup!="both" and side=="all":
                    for axis in ("product","gpu","batch","early","alarm"):
                        blocks=defaultdict(list)
                        for item in data:
                            blocks[item[axis]].append(item)
                        for level,subset in sorted(blocks.items()):
                            strata.append(dict(support=sup,arm=arm,axis=axis,level=level,**point(subset)))
            for a in ("fixed28","guard","all28","all20","all76","h24"):
                for b in h.WIDTH:
                    if a==b or (a not in ("fixed28","guard") and b not in ("global","full","div","all28","all20")):
                        continue
                    for col,metric in enumerate(("mean","p95")):
                        diff=est[a][col]-est[b][col]
                        lo,hi=np.quantile(diff[1:],[.025,.975])
                        ci.append(dict(support=sup,role=side,arm=a,reference=b,metric=metric,
                                 n=len(keys),value=est[a][col][0],control=est[b][col][0],
                                 delta=diff[0],lo=lo,hi=hi,shorter=int((raw[a]<raw[b]).sum())))
    step=defaultdict(list)
    for r in timings:
        step[r["support"],r["arm"],r["rep"]].append(r["ms"])
    for (s,a,b),vals in sorted(step.items()):
        reps.append(dict(support=s,arm=a,rep=b,n=len(vals),mean=np.mean(vals),p50=np.median(vals),p95=np.quantile(vals,.95)))
    return dict(main=main,ci=ci,strata=strata,repeats=reps)


def run(root,stage,out):
    assert not out.exists()
    hashes={}
    manifest,samples,timings,hardware=validate(root,stage,hashes)
    result=dict(cases=samples,timings=timings,hardware=hardware,**aggregate(samples,timings))
    out.mkdir(parents=True)
    sha={}
    for name,items in result.items():
        f=out/(name+".csv")
        table(f,items)
        sha[f.name]=digest(f)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),protocol=h.PROTOCOL,manifest=manifest,
         inputs=hashes,sha=sha,module=digest(__file__),draws=4000,seed=42,workers=len(hardware),cohort=len(samples),
         executions=len(timings),primary="fixed28 vs all28 and all20 mean delta, negative means faster",
         unit="ms per query, one support. Per query median of three serial wall measurements, warm reference, "
         "from CPU patch tensor transfer through all actual decisions and generation. No profiler. "
         "95% intervals resample products together across all methods, cameras and supports, conditional on "
         "the realized GPU assignment. Both pools the two support choices as distinct requests, not dual inference."))
    print(len(hardware),"workers;",len(timings),"timings;",len(samples),"paired rows")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--stage",required=True)
    run(**vars(p.parse_args()))
