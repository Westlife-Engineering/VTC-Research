"""DINO74a. Query and gallery take different trajectories after an identical B3."""
from contextlib import ExitStack
import sys
import numpy as np
import torch
from common import OUT,expired,parent_file,save
from contrast.score import P
from fastpixels import prepare,device_rgb
from reexpand.cross_times import BOTH,Time,Timed
from reexpand.dense import head,centers
from reexpand.folds import data,observe
from reexpand.propose import Tap
from reexpand.stage import Stage,Route,early_values
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.encoder import Small
from smalltower.service import upload
from subpatch.online import grid


ROUTES={**{s:Time(s,s) for s in BOTH},"M392":Route(784,11,3,11,392,"mean"),"F":Route(784,11)}


def arm(a,b):
    return f"q-{a}.ref-{b}"


def legacy(k):
    obj=ROUTES[k]
    if isinstance(obj,Route):
        return 0,obj.name
    return (1,obj.old) if obj.old is not None else (2,obj.name)


def maintain(p,jobs,stages,tap,cfg,probe):
    rows,h,rest,refs=data(cfg["pool"],p,cfg["fold"])
    meta=read(jobs[0],p+".json")
    assert meta==dict(ids=[r["id"] for r in rows+h],refs=[r["id"] for r in refs],rest=[r["id"] for r in rest])
    items=rows+h+rest
    full=dict(meta,observed=[r["id"] for r in items])
    assert read(jobs[1],p+".json")==read(jobs[2],p+".json")==full
    if probe:
        items=items[:24]
    support=[device_rgb(load_rgb(r)) for r in refs]
    early=early_values(tap,support)
    banks={k:s.build(support,early) for k,s in stages.items()}
    tab=grid(784)
    model=head(cfg["fit"],p)
    results={(k,j):[] for k in stages for j in stages}
    shared=[]
    with np.load(parent_file(jobs[0],p+".npz")) as f:
        ranks=np.argsort(-f["aligned"][:len(items)],axis=1,kind="stable")
    for row,rank in zip(items,ranks,strict=True):
        expired()
        rgb=device_rgb(load_rgb(row))
        for key,stage in stages.items():
            z,h3,selected=upload(stage,rgb)
            if key in BOTH:
                np.testing.assert_array_equal(selected.cpu().numpy(),rank)
            for j,b in banks.items():
                results[key,j].append(observe(z,h3,b[0],tab))
        indices=np.concatenate([v[-1][1] for v in results.values()])
        first=np.unique(indices,return_index=True)[1]
        sparse=np.concatenate([v[-1][3] for v in results.values()])
        shared.append((indices[first],sparse[first]))
    n=len(items)
    counts=np.array([len(i) for i,v in shared],np.int32)
    out=dict(ptr=np.r_[0,np.cumsum(counts)],ids=np.concatenate([i for i,v in shared]).astype("<u2"),
             features=np.concatenate([v for i,v in shared]))
    with ExitStack() as stack:
        prior=[stack.enter_context(np.load(parent_file(j,p+".npz"))) for j in jobs]
        for k,(_,keep) in banks.items():
            z,old=legacy(k)
            np.testing.assert_array_equal(keep.cpu().numpy(),prior[z][old+".support"])
        for (a,b),scores in results.items():
            s,ix,near,t=map(np.stack,zip(*scores,strict=True))
            np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
            point=centers((near.astype(float)-s[:16].mean())/s[:16].std(),ix,t,56,model)
            # The same selected row and normalization shape must have the same B3 descriptor.
            idx=np.stack([out["ptr"][j]+np.searchsorted(q,ix[j]) for j,(q,v) in enumerate(shared)])
            np.testing.assert_array_equal(out["ids"][idx],ix)
            np.testing.assert_array_equal(out["features"][idx],t)
            z,old=legacy(a)
            for field,v in dict(s=s,ix=ix,point=point,near=near,third=t).items():
                if a==b:
                    np.testing.assert_array_equal(v,prior[z][old+"."+field][:n])
                # Off-diagonal scores, positions and local neighborhoods are small.
                # Store a single shared normalized B3 field separately, not 36 copies per row.
                if field!="third":
                    out[arm(a,b)+"."+field]=v
    np.savez_compressed(OUT/(p+".npz"),**out)
    save(p+".json",dict(meta,observed=[r["id"] for r in items]))
    print(p,n,len(results),flush=True)
    return dict(product=p,rows=n,paths=len(results),diagonal=len(stages)*n)


@torch.inference_mode()
def main():
    jobs=parents()[:3]
    cfg=read(jobs[0])
    assert read(jobs[2])["source"]==read(jobs[1])["source"]==jobs[0]
    assert read(jobs[2])["old"]==jobs[1] and not any(read(j)["probe"] for j in jobs)
    probe="probe" in sys.argv
    prepare(784)
    t=Small(cfg["asset"])
    tap=Tap(t,3)
    stages={k:(Timed(t,r) if isinstance(r,Time) else Stage(t,r)) for k,r in ROUTES.items()}
    checks=[maintain(p,jobs,stages,tap,cfg,probe) for p in (P[:1] if probe else P)]
    table("checks.csv",checks)
    save("summary.json",dict(jobs=jobs,fold=cfg["fold"],fit=cfg["fit"],asset=cfg["asset"],pool=cfg["pool"],
         probe=probe,arms={k:r.name for k,r in ROUTES.items()},peak_mib=torch.cuda.max_memory_allocated()/2**20,
         design="All 6x6. The same B3 key template, excluding the current reference when building. "
                "Change either or both post-B3 paths. Each bank still has eight full 56x56 key sets."))


if __name__=="__main__":
    main()
