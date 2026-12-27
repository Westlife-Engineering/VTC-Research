"""T01 and follow-ups. Single-card B1, RGB in memory through synchronized host score.

No tracing profiler here. One warm-up of ten complete requests per arm, then
a forward/reverse palindrome of full same-order and reverse-order passes.
"""
import argparse
import contextlib
import csv
import json
import os
import subprocess as sp
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import OUT, PRODUCTS, expired, product_rows, save, sha
from engine import Engine
from layout.pilot import uniform, map_score
from roles.data import load_rgb
from vision import prefix
from vision.grid import neighbors


def clock():
    return time.perf_counter_ns()


def stat(s):
    x=np.asarray(s,dtype=np.float64)
    return dict(n=len(x), total_ms=float(x.sum()), mean_ms=float(x.mean()),
                p50_ms=float(np.median(x)), p95_ms=float(np.percentile(x,95)),
                min_ms=float(x.min()), max_ms=float(x.max()))


def profile_host():
    """Sample external compute processes and clocks off the critical path."""
    card=os.environ["CUDA_VISIBLE_DEVICES"]
    def smi(fields,section):
        return sp.check_output(["nvidia-smi","--id="+card,"--query-"+section+"="+fields,
                                "--format=csv,noheader,nounits"], timeout=8,text=True).strip()
    jobs=smi("pid,used_memory","compute-apps")
    return dict(time=time.time(), processes=jobs, foreign=[line for line in jobs.splitlines()
                if int(line.split(",")[0])!=os.getpid()], state=smi(
                    "uuid,memory.used,utilization.gpu,temperature.gpu,clocks.sm,clocks.mem,power.draw","gpu"))


@contextlib.contextmanager
def observe():
    end=threading.Event()
    observations=[]
    def sample():
        try:
            while not end.is_set():
                observations.append(profile_host())
                end.wait(1)
        except Exception as err:
            observations.append(dict(error=repr(err)))
    monitor=threading.Thread(target=sample,daemon=True)
    monitor.start()
    try:
        yield observations
    finally:
        end.set()
        monitor.join(timeout=20)
        save("occupancy.json",dict(pid=os.getpid(),samples=observations))
        if not observations or any(z.get("error") or z.get("foreign") for z in observations):
            raise RuntimeError("unverified exclusivity; keep the raw measurements, do not use")


def examples(per_label, offset=0):
    by={}
    for p in PRODUCTS:
        split=product_rows(p)
        dev=sorted(split["dev"],key=lambda r:sha(f"T01/42/{r['id']}".encode()))
        by[p]={label:[r for r in dev if r["label"]==label][offset:offset+per_label] for label in (0,1)}
        assert all(len(q)==per_label for q in by[p].values())
    return [by[p][y][i] for i in range(per_label) for y in (0,1) for p in PRODUCTS]


class Request:
    def __init__(self, e):
        self.e=e
        self.banks={}
        self.masks={}
        self.coords={k:uniform(k,e.device) for k in (72,192)}

    def bank(self, product, side, layer):
        key=(product,side,layer)
        if key in self.banks:
            return self.banks[key]
        if side not in self.masks:
            self.masks[side]=neighbors(side,self.e.device)
        block=16 if layer=="gate" else int(layer)
        vectors=[]
        for row in product_rows(product)["ref"]:
            st=prefix.advance(self.e,prefix.start(self.e,load_rgb(row),side),block)
            x=st.raster()
            vectors.append(x.float().mean(1) if layer=="gate" else prefix.normalized(x))
        if layer=="gate":
            vectors=F.normalize(torch.cat(vectors),dim=-1)
        self.banks[key]=vectors
        return vectors

    def prepare(self, arms):
        for arm in arms:
            op,side=arm.split("@")
            for prod in PRODUCTS:
                if op.startswith("b"):
                    self.bank(prod,int(side),op[1:])
                if op.startswith("gate"):
                    self.bank(prod,int(side),"gate")

    def __call__(self, arm, product, image, cuts):
        e=self.e
        op,s=arm.split("@")
        side=int(s)
        n=(side//28)**2
        k=None
        depth=32
        reference_count=0
        extra={}
        if op.startswith("b"):
            depth=int(op[1:])
            state=prefix.advance(e,prefix.start(e,image,side),depth)
            refs=self.banks[(product,side,op[1:])]
            reference_count=len(refs)
            score=prefix.top2(prefix.visual_map(state.raster(),refs,self.masks[side]))
            k=0
        else:
            p=e.prepare(image,side,taps=(16,) if op.startswith("gate") else ())
            if op=="full":
                read=e.read(p)
            else:
                assert side==672
                if op.startswith("gate"):
                    bank=self.banks[(product,side,"gate")]
                    reference_count=len(bank)//n
                    d=map_score(p["blocks"][16].float().mean(1),bank,1)
                    risk=float(d.topk(2).values.mean())
                    trigger=risk>cuts[product]
                    extra=dict(risk=risk, high=trigger)
                    budget=192 if trigger else 72
                else:
                    budget=int(op[1:])
                ix,groups=self.coords[budget]
                if op.startswith("m"):
                    z=p["visual"][groups].float().mean(1).half()
                else:
                    z=p["visual"][ix]
                read=e.read(p,z,ix)
            k=read["k"]
            score=read["score"]
            extra.update(length=read["first_length"])
        return dict(side=side,n=n,k=k,ratio=k/n,vision_depth=depth,lm_depth=36 if k else 0,
                    score=score,references=reference_count,**extra)


@torch.inference_mode()
def measure(arms, per_label, request_factory=Request, cuts=None, offset=0):
    assert len(arms)==len(set(arms))
    rows=examples(per_label,offset)
    images=[load_rgb(r) for r in rows]
    assert len({r["id"] for r in rows})==len(rows)
    e=Engine()
    runner=request_factory(e)
    runner.prepare(arms)
    torch.cuda.synchronize()
    save("plan.json",dict(arms=arms,warmup=10,query_ids=[r["id"] for r in rows],cuts=cuts,
                          input="memory RGB full native resolution",output="first host score, no generation",
                          score="fp16 full vocabulary all positions projection; fp32 log_softmax",batch=1))
    records=[]
    seen={}
    peaks={}
    with observe(), (OUT/"latency.jsonl").open("x") as f:
        for phase in ("warmup","forward","reverse"):
            order=arms if phase!="reverse" else list(reversed(arms))
            for arm in order:
                expired()
                torch.cuda.reset_peak_memory_stats()
                indices=list(range(len(rows)))
                if phase=="reverse":
                    indices.reverse()
                if phase=="warmup":
                    indices=[i%len(rows) for i in range(10)]
                part=[]
                for i in indices:
                    row=rows[i]
                    image=images[i]
                    product=row["product"]
                    torch.cuda.synchronize()
                    t0=clock()
                    item=runner(arm,product,image,cuts)
                    torch.cuda.synchronize()
                    t1=clock()
                    assert np.isfinite(item["score"])
                    key=arm,row["id"]
                    assert seen.setdefault(key,item)==item, (key,item,seen[key])
                    record=dict(phase=phase,arm=arm,id=row["id"],product=product,ms=(t1-t0)/1e6,**item)
                    part.append(record)
                    f.write(json.dumps(record, allow_nan=False) + "\n")
                f.flush()
                if phase!="warmup":
                    records.extend(part)
                    peaks[arm]=max(peaks.get(arm,0),torch.cuda.max_memory_allocated()/2**20)
                    print(phase,arm,stat([r["ms"] for r in part]))
    summary={}
    for arm in arms:
        data=[r for r in records if r["arm"]==arm]
        assert len(data)==2*len(rows)
        assert [r["id"] for r in data]==[r["id"] for r in rows+rows[::-1]]
        summary[arm]=dict(**stat([r["ms"] for r in data]),peak_mib=peaks[arm],
                          pass_mean_ms=[float(np.mean([r["ms"] for r in data if r["phase"]==phase]))
                                        for phase in ("forward","reverse")],
                          k_mean=float(np.mean([r["k"] for r in data])),k_min=min(r["k"] for r in data),
                          k_max=max(r["k"] for r in data))
    save("summary.json",dict(arms=summary,objects=len(rows),passes=2,per_label=per_label,offset=offset,exclusive=True))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--offset",type=int,default=0)
    ap.add_argument("--per-label",type=int,default=4)
    ap.add_argument("--arms",nargs="+",default=["full@392","full@504","full@560","full@616","full@672",
            "u72@672","u192@672","gate@672","m192@672","b16@392","b24@392","b16@672","b24@672"])
    a=ap.parse_args()
    from common import parent_file
    control=json.loads((OUT/"config.json").read_text())["parent_run_ids"][0]
    cfg=json.loads(parent_file(control,"summary.json").read_text())
    measure(a.arms,a.per_label,offset=a.offset,cuts={p:cfg[p]["b16"]["gate_cut"] for p in PRODUCTS})
