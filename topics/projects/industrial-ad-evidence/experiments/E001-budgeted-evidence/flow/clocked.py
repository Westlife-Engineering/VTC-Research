"""DINO22e. Closed-loop, timed release of original, already decoded dev RGB."""
import json
import os
from time import perf_counter_ns as clock, sleep, time

import numpy as np
import torch

from common import OUT, expired, parent_file, read_jsonl, save
from evidence.verify import groups
from fastpixels import prepare, device_rgb
from flow.backlog import replay
from flow.batch import NAME, ARM, pair_score, rings
from flow.overlap import Overlap
from flow.simulate import fifo
from roles.data import load_rgb
from scorecard import parents, read, table
from smalltower.check_peaks import Several
from smalltower.encoder import Small
from smalltower.views import Forward
from timing import observe

MS = 1_000_000
GAP = 14


def run(images,one,double,policy):
    """Never poll for a second arrival. Release both answers jointly if paired."""
    torch.cuda.synchronize()
    output = []
    wall = time()
    t0 = clock()+5*MS
    i = 0
    while i<len(images):
        due = t0+i*GAP*MS
        while (remaining:=due-clock())>0:
            sleep(remaining*1.e-9)
        start = clock()
        pair = policy=="ready" and i+1<len(images) and start>=due+GAP*MS
        answers = double(images[i:i+2]) if pair else [one(images[i])]
        torch.cuda.synchronize()
        finish = clock()
        output.append((i,start-t0,finish-t0,answers))
        i += len(answers)
    return wall,output


def analyze(key,events,ids,expected,one,two,log):
    waits=[];replies=[];lags=[];work=[];durations=[]
    old = 0
    for i,t,u,results in events:
        n = len(results)
        assert len(waits)==i and t>=max(old,i*GAP*MS) and u>t
        is_pair = key["policy"]=="ready" and i+1<len(ids) and t>=(i+1)*GAP*MS
        assert n==1+int(is_pair)
        lags.append((t-max(old,i*GAP*MS))/MS)
        old = u
        for j,item in enumerate(results,i):
            assert json.loads(json.dumps(item))==expected[ids[j]]
            waits.append(t/MS-j*GAP)
            replies.append(u/MS-j*GAP)
            work.append((u-t)/MS/n)
            durations.append((u-t)/MS)
        row = dict(**key,i=i,start_ns=t,finish_ns=u,ids=ids[i:i+n],obs=results)
        print(json.dumps(row,allow_nan=False),file=log)
    assert len(waits)==100 and min(waits)>=0
    if key["policy"]=="single":
        sim = fifo(one[None],np.array([GAP]))[1][0]
        ideal = fifo(np.asarray(durations)[None],np.array([GAP]))[1][0]
        assert np.all(np.array(replies)>=ideal-1.e-6)
        slack = np.mean(replies-ideal)
    else:
        sim = replay(one,two,GAP)[1]
        slack = ""
    return dict(**key,items=100,groups=len(events),paired=2*(100-len(events)),
                service=np.mean(work),elapsed=np.mean(durations),wait=np.mean(waits),
                wait95=np.percentile(waits,95),mean=np.mean(replies),p95=np.percentile(replies,95),
                over25=np.mean(np.array(replies)>25),carry=max(0.,replies[-1]-GAP),
                lag_mean=np.mean(lags),lag95=np.percentile(lags,95),lag_max=max(lags),
                prior_mean=sim.mean(),prior_p95=np.percentile(sim,95),b1_no_dispatch_gap=slack)


@torch.inference_mode()
def main():
    source,audit,t12 = parents()[:3]
    cfg = read(audit)
    assert cfg["exact"] and cfg["source"]==source and cfg["original"]==t12
    prior = read_jsonl(parent_file(source,"latency.jsonl"))
    expected = {r["id"]:[r["alert"],r["obs"]] for r in read_jsonl(parent_file(t12,"latency.jsonl"))
                if r["phase"]=="forward" and r["arm"]==NAME}
    blocks = []
    with observe() as probes,(OUT/"clock.jsonl").open("x") as log:
        tower = Small(read(t12)["asset"])
        prepare((280,784))
        programs = {(s,(12,)):Several(tower,s,(12,)) for s in (280,784)}
        two = {s:Overlap(tower,s) for s in (280,784)}
        for k,p in enumerate(("bottle_cap","tape")):
            rows,_,_,refs = groups(p)
            dev = rows[16:]
            rt = Forward(programs,[device_rgb(load_rgb(r)) for r in refs],
                         [device_rgb(load_rgb(r)) for r in rows[:16]],{NAME:ARM})
            meta = read(source,p+".json")
            assert [r["id"] for r in dev]==meta["ids"] and meta["cut"]==rt.cut[NAME]
            images = [load_rgb(r) for r in dev]
            solo = lambda im:rt.score(im,NAME,ARM)
            double = lambda ims:pair_score(two,rt,ims)
            for i in range(10):
                solo(images[i])
                double(images[i:i+2])
            order = dict(rings(p,dev))["1"]
            for rep,phase in enumerate(("forward","reverse","reverse","forward")):
                expired()
                seq = order if phase=="forward" else order[::-1]
                ids = [dev[i]["id"] for i in seq]
                arr = [images[i] for i in seq]
                pairs = [e for e in prior if e["case"]=="1" and e["phase"]==phase and e["product"]==p]
                assert ids==[e["ids"][0] for e in pairs]
                base = np.array([e["first_ms"] for e in pairs])
                batch = np.array([e["b2_ms"] for e in pairs])
                batch[-1] = -1
                for j,policy in enumerate(("single","ready")[::(-1)**(rep+k)]):
                    load = os.getloadavg()[0]
                    start,events = run(arr,solo,double,policy)
                    key = dict(product=p,rep=rep,phase=phase,policy=policy,priority=j,
                               host_load=load,wall=start)
                    detail = analyze(key,events,ids,expected,base,batch,log)
                    log.flush()
                    print(p,rep,policy,detail["p95"],flush=True)
                    blocks.append(detail)
    assert {r["state"].split(",")[0] for r in probes}=={cfg["uuid"]}
    table("clocked.csv",blocks)
    stats = []
    for p in ("all","bottle_cap","tape"):
        for policy in ("single","ready"):
            z = [r for r in blocks if (p=="all" or p==r["product"]) and r["policy"]==policy]
            averages = {k:np.mean([r[k] for r in z]) for k in list(z[0])[7:] if z[0][k]!=""}
            stats.append(dict(product=p,policy=policy,n=len(z),**averages,
                         p95_min=min(r["p95"] for r in z),p95_max=max(r["p95"] for r in z)))
    table("means.csv",stats)
    save("summary.json",dict(source=source,audit=audit,original=t12,uuid=cfg["uuid"],samples=len(probes),
         gap_ms=GAP,products=["bottle_cap","tape"],n=len(blocks)*100,
         scope="Wall clock replay of preloaded RGB. Fixed deadlines from perf_counter_ns, no external ingress."))


if __name__=="__main__":
    main()
