"""J03. Match all four patch phases with a shared or free *translation*.

The supports use shifts in native, unmerged patch units. A candidate is legal
only when the whole translated 2 x 2 footprint stays within the frame.
"""
import itertools
import torch
from support.sweep import matrix, versions, main


def translations(side,device,region):
    take,okay,_=region
    grid=side//28
    cells=torch.arange(grid*grid,device=device)
    origin=2*torch.stack((cells//grid,cells%grid),1)
    phase=torch.tensor(list(itertools.product((0,1),repeat=2)),device=device)
    plans={}
    for name,steps in (("even",(-2,0,2)),("near",(-1,0,1)),("dense",(-2,-1,0,1,2))):
        offsets=torch.tensor(list(itertools.product(steps,repeat=2)),device=device)
        top=origin[:,None]+offsets
        valid=((top>=0)&(top<=2*grid-2)).all(-1)
        xy=top[:,:,None]+phase
        cell=(xy[...,0]//2)*grid+xy[...,1]//2
        sub=(xy[...,0]%2)*2+xy[...,1]%2
        index=(take[:,:,None,None]==cell[:,None]) & okay[:,:,None,None]
        assert torch.all(index.sum(1)[valid]==1)
        if name!="dense":
            assert torch.equal(valid.sum(1),okay.sum(1))
        if name=="even":
            assert (sub==torch.arange(4,device=device)).all()
        # Flatten [neighbour, query phase, reference phase] to gather by lookup.
        ids=index.int().argmax(1)*16+torch.arange(4,device=device)*4+sub
        plans[name]=(valid,ids)
    return plans


def shifted(x,bank,region,plans):
    q=versions(x)
    d=matrix(q[0],bank[0],region)
    n,b=d.shape[:2]
    out={"independent":d.amin((1,2,4)).amax(-1),
         "both_mean":matrix(q[1],bank[1],region).amin((1,2,3,4))}
    t=d.reshape(n,b,-1)
    for name,(valid,index) in plans.items():
        ix=index.flatten(1)[:,None].expand(-1,b,-1)
        a=t.gather(-1,ix).reshape(n,b,-1,4).masked_fill(~valid[:,None,:,None],torch.inf)
        out[name+"_free"]=a.amin((1,2)).amax(-1)
        out[name+"_ref"]=a.amin(2).amax(-1).amin(1)
        out[name+"_move"]=a.amin(1).amax(-1).amin(1)
        out[name+"_joint"]=a.amax(-1).amin((1,2))
        assert (out[name+"_free"]>=out["independent"]).all()
        assert (out[name+"_joint"]>=out[name+"_ref"]).all()
        assert (out[name+"_joint"]>=out[name+"_move"]).all()
    assert torch.equal(out["even_joint"],d.diagonal(dim1=-2,dim2=-1).amax(-1).amin((1,2)))
    assert torch.equal(out["even_free"],d.diagonal(dim1=-2,dim2=-1).amin((1,2)).amax(-1))
    for mode in ("free","ref","move","joint"):
        assert (out["dense_"+mode]<=out["near_"+mode]).all()
        assert (out["dense_"+mode]<=out["even_"+mode]).all()
    return out


if __name__=="__main__":
    main(shifted,translations)
