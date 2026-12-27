"""Shard inputs and per-worker receipts. Frozen phase data only."""
from __future__ import annotations
import research_limit as window
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from collections import defaultdict

from control import E,R,disks,get,sha,digest,now,put,append,packed
from launch import TASKS, manifest


def rows(keys):
    out=[]
    for name in keys:
        items=[json.loads(r) for r in manifest(name).open("rb")]
        assert all(t["role"]==({"smoke":"A","regression":"A","latency_A":"A"}.get(name,name))
                   for t in items)
        out.extend(items)
    assert len({r["id"] for r in out}) == len(out) > 0
    return out


def product(row):
    return row["dataset"] + "/" + row["product"]


def grouped(samples):
    group=defaultdict(list)
    for row in samples:
        group[product(row)].append(row)
    return dict(sorted(group.items()))


def sha_tensor(x):
    import torch
    return hashlib.sha256(memoryview(x.detach().contiguous().view(torch.uint8).cpu().numpy()).cast("B")).hexdigest()


def rgb(row):
    from ivt.spec import PROMPT, verified_image
    assert row["prompt"]==PROMPT and row["source"]==row["dataset"] and row["category"]==row["product"]
    image = verified_image(row["image"],row["sha256"])
    assert list(image.size)==row["size"]
    return image


class Shard:
    def __init__(self):
        window.admit(R)
        self.start=time.monotonic()
        file, i, n = sys.argv[1:]
        self.i,self.n=int(i),int(n)
        assert 0<=self.i<self.n<=8
        self.root=Path(file).parent
        self.f=get(file); self.cfg=self.f["config"]
        self.w=self.root/f"attempt-001/shard-{self.i:02d}"
        assert os.fstat(int(os.environ["E003_LEASE_FD"])).st_ino==(R/"locks/workers.lock").stat().st_ino
        assert self.root==TASKS/self.f["run_id"]
        assert get(self.w/"launch.json")["card"]["uuid"]==os.environ["CUDA_VISIBLE_DEVICES"]
        assert self.f["config_hash"]==digest(self.cfg)
        assert all(sha(E/s)==h for s,h in self.f["code"].items())
        assert all(sha(p)==h for p,h in self.f["assets"].items())
        assert all(sha(manifest(s,self.cfg))==h for s,h in self.f["samples"].items())
        assert self.f["environment"]==sha(R/"provenance/assets.json")
        self.count=0
        print(now(),"start",self.f["run_id"],self.i,self.n,os.getpid(),os.environ["CUDA_VISIBLE_DEVICES"],flush=True)

    def progress(self, **kw):
        window.remaining()
        self.count+=1
        rec=dict(utc=now(),seconds=time.monotonic()-self.start,count=self.count,**kw)
        if self.count==1:
            put(self.w/"first.json",rec,new=True)
        put(self.w/"progress.json",rec)
        print(packed(rec).decode(),flush=True)

    def finish(self, files, **kw):
        import torch
        torch.cuda.synchronize()
        assert self.count>0 and not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
        evidence={str(p):{"bytes":p.stat().st_size,"sha256":sha(p)} for p in files}
        rec=dict(utc=now(),run_id=self.f["run_id"],shard=self.i,n=self.n,
                 peak_bytes=torch.cuda.max_memory_allocated(),reserved_bytes=torch.cuda.max_memory_reserved(),
                 seconds=time.monotonic()-self.start,files=evidence,**kw)
        put(self.w/"done.json",rec,new=True)
        print("accepted-shard",self.i,sha(self.w/"done.json"),flush=True)
