"""Compare CUDA replay, equivalent eager code and the unmodified M05 paths."""
import torch
from common import save,expired
from contrast.runtime import Paths,plans,spec,name,start,advance
from contrast.score import P
from evidence.verify import groups
from roles.data import load_rgb
from scorecard import parents,read
from accelerated.static import Runtime,lookup
from accelerated.audit import models,layouts,sources
from engine import tensor_hash


@torch.inference_mode()
def main():
    root,ctrl,*prior=parents()
    e=models(ctrl)
    fast=layouts(e)
    p=P[0]
    r=Paths(e,p,sources(root),read(root,p+".json"))
    runtime=Runtime(fast,r.banks,r.norm,r.cut)
    slots=list(plans())
    seed=load_rgb(groups(p)[3][0])
    runtime.capture(slots,seed)
    save("capture.json",runtime.build)
    checks=[]
    images=[load_rgb(q) for q in r.rows[:4]]
    for j in [0,1,2,3,0]:
        im=images[j]
        row=r.rows[j]
        for base,key in runtime.captures:
            expired()
            st=start(e,im,key)
            if base:
                advance(e,st,base)
                runtime.stage(im,base)
            z=advance(e,st,key)
            patches,cells=lookup(r.banks[key],z)
            assert torch.equal(r.banks[key](z),cells)
            replay,score=runtime.stage(im,key,base)
            assert torch.equal(st.x,replay.hidden) and torch.equal(cells,replay.cells)
            assert torch.equal(patches,replay.raw)
            err=r.verify(row,(key,None,"fixed"),score,False)
            checks.append(dict(id=row["id"],base=base,key=key,error=err,feature=tensor_hash(st.x),
                               patches=tensor_hash(patches),cells=tensor_hash(cells)))
        print("checked",j,len(checks))
    actions=[]
    for slot in slots:
        key=name(slot)
        for called in sorted({r.calls[key,q["id"]] for q in r.rows}):
            row=next(q for q in r.rows if r.calls[key,q["id"]]==called)
            im=load_rgb(row)
            actual=runtime.run(im,slot)
            control=r.run(im,slot)
            assert actual==control
            err=r.verify(row,slot,*actual)
            actions.append(dict(id=row["id"],arm=key,call=called,error=err))
    save("stages.json",checks)
    save("actions.json",actions)
    save("summary.json",dict(product=p,stages=len(checks),actions=len(actions),capture=runtime.build,
                              max_error=max(r["error"] for r in checks+actions),peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
