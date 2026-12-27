"""Integer translations after frozen resizing. Never consult a mask or label."""
from dataclasses import asdict
import sys
import numpy as np
import torch
from common import OUT,expired,parent_file,save
from fastpixels import device_rgb,resize,prepare
from reexpand.dense import head
from reexpand.exit_depth import collect
from reexpand.folds import observe
from reexpand.stage import Route,programs
from roles.data import load_rgb
from scorecard import parents,read,table
from shiftphase.design import MODES,SHIFTS,sources
from smalltower.encoder import Small
from smalltower.peaks import PeakBank
from subpatch.online import grid

def shift(data,kind,dy,dx):
    assert not dy or not dx
    n=data.shape[1]
    d=dy or dx
    if kind=="frame":
        assert dy==0 and abs(dx)<=28
        out=torch.empty_like(data)
        out[:]=torch.tensor((124,116,104),device=out.device,dtype=out.dtype)
        out[:,:,28+dx:n-28+dx]=data[:,:,28:n-28]
        assert torch.equal(out[:,:,28+dx:n-28+dx],data[:,:,28:n-28])
        return out
    assert kind in ("edge","mirror")
    if not d:
        return data
    j=torch.arange(n,device=data.device)-d
    idx=j.clamp(0,n-1) if kind=="edge" else torch.minimum(j.abs(),2*n-2-j)
    out=data.index_select(1 if dy else 2,idx)
    return out

def encode(stage,img):
    stage.input.copy_(img)
    return stage.capture()

def bank(stage,tap,refs):
    early=None
    if tap:
        values=torch.stack([encode(tap,a)[0].clone() for a in refs])
        early=values.permute(1,0,2,3).reshape(784,32,384).contiguous()
        stage.early.copy_(early)
    features=[];kept=[]
    for j,r in enumerate(refs):
        if tap:
            stage.exclude[j]=True
        z,_,ix=encode(stage,r)
        features.append(z.clone())
        kept.append(ix.clone())
        if tap:
            stage.exclude[j]=False
    return PeakBank(torch.stack(features),stage.side),early,torch.stack(kept).cpu().numpy().astype(np.uint16)

def product(p,rows,refs,stage,tap,prior,prefix,model,probe):
    if probe:
        rows=rows[:22]
    side=stage.side
    tab=grid(side)
    data=torch.stack([resize(device_rgb(load_rgb(r)),side) for r in refs+rows])
    out={};details=[]
    canonical={}
    for j,(kind,dy,dx) in enumerate(SHIFTS):
        if probe and j not in (0,1,3,13,14):
            continue
        expired()
        batch=shift(data,kind,dy,dx)
        keyed=bank(stage,tap,batch[:8])
        out[f"{j}.support"]=keyed[-1]
        if dy==dx==0:
            base=batch
            original=keyed
            pairs=(("base",base,original),)
        else:
            pairs=(("Q",batch,original),("R",base,keyed),("QR",batch,keyed))
        if not tap and dy==dx==0:
            canonical.clear()
        for label,fields,(b,early,_) in pairs:
            if tap:
                stage.early.copy_(early)
            rec=[];active=[]
            for i,img in enumerate(fields[8:]):
                expired()
                if label=="R" and not tap:
                    z,h=canonical[i]
                else:
                    z,h,ix=encode(stage,img)
                    if tap:
                        active.append(ix.cpu().numpy().astype(np.uint16))
                    elif label=="base":
                        canonical[i]=(z.clone(),h.clone())
                rec.append(observe(z,h,b,tab))
            pack=collect(rec,side//14,model)
            if j==0:
                with np.load(parent_file(prior,p+".npz")) as old:
                    for key,x in pack.items():
                        np.testing.assert_array_equal(x,old[prefix+key][:len(rows)])
                    if tap:
                        np.testing.assert_array_equal(keyed[-1],old[prefix+"support"])
            if active:
                pack["kept"]=np.stack(active)
            out.update({f"{j}.{label}.{key}":v for key,v in pack.items()})
            details.append(dict(product=p,index=j,kind=kind,dy=dy,dx=dx,condition=label,items=len(rows),
                                verified=len(rows) if j==0 else 0))
        print(p,j,kind,dy,dx,len(rows),flush=True)
    np.savez_compressed(OUT/(p+".npz"),**out)
    save(p+".json",dict(ids=[v["id"] for v in rows],refs=[v["id"] for v in refs]))
    return details

@torch.inference_mode()
def main():
    mainjob,u,v=parents()[:3]
    info=read(mainjob)
    assert info["fold"]==0 and not info["probe"]
    for a,side in ((u,672),(v,784)):
        z=read(a)
        assert z["side"]==side and not z["probe"] and z["sources"][0]==mainjob
        assert z["fit"]==info["fit"] and z["assets"]==info["asset"]
    probe="probe" in sys.argv
    modes=MODES if probe else (sys.argv[1],)
    prepare((672,784))
    jobs=sources(mainjob)
    tower=Small(info["asset"])
    checks=[]
    for mode in modes:
        assert mode in MODES
        route=Route(784,11,3,11,392,"mean") if mode=="mean" else Route(int(mode),11)
        stages,taps=programs(tower,[route])
        prior=dict(zip(MODES,(mainjob,u,v),strict=True))[mode]
        prefix=("" if mode=="mean" else "f0.")+route.name+"."
        for p,(rows,refs) in jobs.items():
            details=product(p,rows,refs,stages[route],taps.get(3),prior,prefix,head(info["fit"],p),probe)
            checks.extend(dict(mode=mode,**row) for row in details)
            if probe:
                for ext in (".json",".npz"):
                    (OUT/(p+ext)).rename(OUT/(mode+"-"+p+ext))
                break
    table("checks.csv",checks)
    save("summary.json",dict(modes=modes,probe=probe,source=mainjob,asset=info["asset"],fit=info["fit"],
            shifts=SHIFTS,verified=sum(r["verified"] for r in checks),peak_mib=torch.cuda.max_memory_allocated()/2**20,
            design="Frozen T16 and per-condition T16 recorded. Q query, R reference, QR both. No GT."))
if __name__=="__main__":
    main()
