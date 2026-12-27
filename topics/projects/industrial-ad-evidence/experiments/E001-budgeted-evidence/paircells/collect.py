"""D79a. One dense bank per rule. Audit all old 4/1 layouts on the probe."""
import sys
import numpy as np
import torch
from common import OUT,expired,parent_file,save
from contrast.score import P
from fastpixels import prepare,device_rgb
from paircells.coupling import PairStage,plan,Group,legacy
from reexpand.dense import head,centers
from reexpand.folds import data,observe
from reexpand.propose import Tap
from reexpand.stage import early_values
from reexpand.timing_split import expected
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.encoder import Small
from smalltower.service import upload
from subpatch.online import grid


def collect(p,job,cfg,base,tap,stages,probe):
    rows,h,rest,refs=data(cfg["pool"],p,cfg["fold"])
    meta=read(job,p+".json")
    assert meta==dict(ids=[r["id"] for r in rows+h],rest=[r["id"] for r in rest],refs=[r["id"] for r in refs])
    items=rows+h+rest
    ids=[r["id"] for r in items]
    assert read(base,p+".json")==dict(meta,observed=ids)
    if probe:
        items=items[:28]
    model=head(cfg["fit"],p)
    ref=[device_rgb(load_rgb(r)) for r in refs]
    early=early_values(tap,ref)
    banks={r:stage.build(ref,early) for r,stage in stages.items()}
    support=next(iter(banks.values()))[1].cpu().numpy().astype("<u2")
    tab=grid(784)
    out={"support":support}
    values={r:[] for r in stages}
    choices={r:[] for r in stages if r.pairs}
    with np.load(parent_file(job,p+".npz")) as f:
        ranks=np.argsort(-f["aligned"][:len(items)],axis=1,kind="stable")
        for k in (98,196,392):
            np.testing.assert_array_equal(f[legacy(k).name+".support"],np.stack([expected(row,k) for row in support]))
        for i,(r,rank) in enumerate(zip(items,ranks,strict=True)):
            expired()
            rgb=device_rgb(load_rgb(r))
            for rule,stage in stages.items():
                if not probe and rule.method=="base" and i not in (0,16):
                    continue
                z,t,selected=upload(stage,rgb)
                np.testing.assert_array_equal(selected.cpu().numpy(),rank)
                values[rule].append(observe(z,t,banks[rule][0],tab))
                if rule in choices:
                    choices[rule].append(stage.choice.cpu().numpy().astype("u1"))
        for rule,arr in choices.items():
            out[rule.name+".choice"]=np.stack(arr)
        if Group(196,"rotate") in choices:
            np.testing.assert_array_equal(out["k196.rotate.choice"],np.roll(out["k196.same.choice"],147,axis=1))
        checks=0
        for rule,arr in values.items():
            np.testing.assert_array_equal(banks[rule][1].cpu().numpy(),support)
            s,ix,near,t=map(np.stack,zip(*arr,strict=True))
            np.testing.assert_array_equal(s,near[:,:,4].astype(float).mean(1))
            basekey=legacy(rule.k).name
            a=f[basekey+".s"][:16] if rule.method=="base" else s[:16]
            pt=centers((near.astype(float)-a.mean())/a.std(),ix,t,56,model)
            if rule.method=="base":
                checks+=len(s)
            for k,v in dict(s=s,ix=ix,point=pt,third=t,near=near).items():
                if rule.method=="base":
                    sel=slice(0,len(items)) if probe else [0,16]
                    np.testing.assert_array_equal(v,f[basekey+"."+k][sel])
                out[rule.name+"."+k]=v
    np.savez_compressed(OUT/(p+".npz"),**out)
    save(p+".json",dict(meta,observed=ids[:len(items)]))
    print(p,len(items),checks,flush=True)
    return dict(product=p,items=len(items),checked=checks)


@torch.inference_mode()
def main():
    job,base=parents()[:2]
    probe="probe" in sys.argv
    cfg=read(job)
    assert not cfg["probe"] and read(base)["source"]==job and read(base)["plan"]=="base"
    prepare(784)
    t=Small(cfg["asset"])
    tap=Tap(t,3)
    rules=plan()+[Group(k,"base") for k in (98,196,392)]
    stages={r:PairStage(t,r) for r in rules}
    record=[collect(p,job,cfg,base,tap,stages,probe) for p in (P[:1] if probe else P)]
    table("checks.csv",record)
    save("summary.json",dict(job=job,base=base,fold=cfg["fold"],probe=probe,fit=cfg["fit"],
         arms={k.name:dict(full=k.full,pairs=k.pairs,length=k.length,positions=k.depth_cost,attention=k.attention_cost) for k in rules},
         peak_mib=torch.cuda.max_memory_allocated()/2**20))
if __name__=="__main__":
    main()
