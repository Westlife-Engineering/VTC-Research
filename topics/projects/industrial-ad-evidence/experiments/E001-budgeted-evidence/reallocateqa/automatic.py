"""NH01. Which parts of the image deserve the twelve extra rows, without seeing the question?"""
from itertools import combinations,product
import json
import sys
import time

import numpy as np
import torch

from attentionqa.mass import representation
from common import OUT,expired,save,sha
from contrast.language import Sharded
from engine import tensor_hash
from identical.freeze import restore
from multitask.read import prepare
from multitask.regions import cells
from multitask.vqa import Answer,template
from reallocateqa.plan import pieces
from reallocateqa.measure import pooling
from scorecard import parents,read

SEED = "NH01/392/49"
POLICY = ("reconstruct","anomaly","weighted")
ARMS = ("mean","random",*(a+"."+b for a,b in product(POLICY,("own","switch"))))
GRID = np.array([cells([i]) for i in range(49)])
BLOCKS = np.array([[i,i+1,i+7,i+8] for i in range(49) if i%7!=6 and i//7!=6])
SETS = np.array([sel for y,x in product(range(2),repeat=2)
                 for sel in combinations([i for i in range(36) if (i//6)%2==y and i%2==x],4)])
EXCLUDE = np.zeros((len(SETS),49),dtype=bool)
EXCLUDE[np.arange(len(SETS))[:,None],BLOCKS[SETS].reshape(-1,16)] = True
assert EXCLUDE.shape==(504,49) and (EXCLUDE.sum(1)==16).all()


def decide(gain,penalty):
    """Exhaust common-phase coarsenings. For each, select the four largest admissible gains."""
    assert gain.shape==(49,) and penalty.shape==(36,)
    valid = np.where(EXCLUDE,-np.inf,gain[None,:])
    hot = np.argsort(-valid,axis=1,kind="stable")[:,:4]
    values = gain[hot].sum(1)-penalty[SETS].sum(1)
    assert np.isfinite(values).all()
    i = int(values.argmax())
    return dict(hot=sorted(hot[i].tolist()),coarse=BLOCKS[SETS[i]].tolist(),score=float(values[i]))


def random_plan(key):
    rng = np.random.default_rng(int(sha((SEED+"/"+key).encode())[:16],16))
    k = int(rng.integers(len(SETS)))
    hot = sorted(rng.choice(np.flatnonzero(~EXCLUDE[k]),4,replace=False).tolist())
    return dict(hot=hot,coarse=BLOCKS[SETS[k]].tolist())


def costs(v,dist):
    """Projected rows always use an ordinary mean, including for the weighted objective."""
    assert v.shape[0]==196 and v.ndim==2 and dist.shape==(196,)
    assert np.isfinite(v).all() and np.isfinite(dist).all()
    small = v[GRID]
    mean = small.mean(1,dtype=np.float64)
    error = ((small-mean[:,None])**2).mean(-1)
    merged = mean[BLOCKS].mean(1)
    large = ((small[BLOCKS]-merged[:,None,None])**2).mean(-1)
    def loss(weight):
        within = (error*weight).sum(1)
        extra = ((large-error[BLOCKS])*weight[BLOCKS]).sum((1,2))
        return within,extra
    w = np.square(dist[GRID].astype(np.float64))
    peak = dist[GRID].max(1).astype(np.float64)
    # One unit of log4 resolution for each winning cell and minus one per coarsened cell.
    return dict(reconstruct=loss(np.ones_like(w)),anomaly=(peak,peak[BLOCKS].sum(1)),weighted=loss(w))


def plan_one(v,dist,key):
    costs_by = costs(v,dist)
    out = {k:decide(*c) for k,c in costs_by.items()}
    out["random"] = random_plan(key)
    # Store small exact sufficient statistics. No dense feature cache is created.
    aux = {k:[a.tolist(),b.tolist()] for k,(a,b) in costs_by.items()}
    return out,aux


def query(e,r):
    im,p,n,d = prepare(e,r)
    plans,objectives = plan_one(p["visual"].float().cpu().numpy(),d.cpu().numpy(),r["sha256"])
    meta = dict(image=r["sha256"],reference=r["reference_sha256"],visual=tensor_hash(p["visual"]),
                refvis=tensor_hash(n["visual"]),repair=p["repair"],refrepair=n["repair"],
                plans=plans,objectives=objectives,dist=d.tolist())
    return im,p,meta


def read_image(e,rd,views,image,ctrl,check):
    im,p,d = image
    ts = [template(e,p,im,v["prompt"],check) for v in views]
    d.update(template=[t["template"] for t in ts],arms={})
    for arm in ARMS:
        if arm=="mean":
            v,ix = representation(p["visual"],"mean")
        else:
            k = arm.split(".")[0]
            z = (ctrl if arm.endswith(".switch") else d)["plans"][k]
            (v,_),ix,area = pooling(p["visual"],pieces(z,"hot"))
        assert len(v)==len(ix)==49
        check_rows = (0,) if check and arm in ("mean","weighted.own") and not d["repair"] else ()
        seq = rd.run(p,ts,v,ix,arm,check_rows)
        d["arms"][arm] = dict(content=tensor_hash(v),selected=ix.tolist(),answers=seq)
    return d


@torch.inference_mode()
def main():
    model,part = sys.argv[1:]
    assert model=="7B"
    ids = parents()
    frozen = ids[2]
    jobs = restore(frozen,part)
    e = Sharded(read(ids[1])["source"])
    rd = Answer(e)
    start = time.monotonic()
    with (OUT/"unsupervised.jsonl").open("x") as f:
        for i,(d,rs) in enumerate(jobs):
            expired()
            # Each own plan is fixed using one product and its prescribed reference alone.
            items = [query(e,r) for r in rs]
            cases = [read_image(e,rd,d["views"],a,items[1-j][2],not i) for j,a in enumerate(items)]
            print(json.dumps(dict(uid=d["uid"],cases=cases),separators=(",",":"),allow_nan=False),file=f,flush=True)
            print(i+1,len(jobs),rd.calls,round(time.monotonic()-start,1))
    save("summary.json",dict(inputs=ids,model=model,frozen=frozen,n=len(jobs),part=part,tokens=rd.ids,
                             arms=ARMS,cap=8,seed=SEED,calls=rd.calls,checks=rd.checks,query_encodes=2*len(jobs),
                             reference_encodes=2*len(jobs),
                             peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
