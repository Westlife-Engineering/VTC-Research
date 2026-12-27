"""D80a. Compare sampling windows after the same resize and detector-coordinate shifts."""
import sys
import numpy as np
import torch
from aperture.input import Projection,SETS,WINDOWS
from common import OUT,expired,parent_file,save,sha
from fastpixels import device_rgb,prepare,resize
from reexpand.dense import head
from reexpand.exit_depth import collect
from reexpand.folds import observe
from reexpand.stage import programs,Route
from roles.data import load_rgb
from scorecard import parents,read,table
from shiftphase.design import MODES,SHIFTS,sources
from shiftphase.extract import bank,shift,encode
from smalltower.encoder import Small
from subpatch.online import grid

WHICH=(0,1,2,3,4,9,10)


def route(mode):
    return Route(784,11,3,11,392,"mean") if mode=="mean" else Route(int(mode),11)


def experiment(tower,base,mode,layout):
    proj=base if layout=="native" else Projection(base,layout)
    tower.network.embeddings.patch_embeddings.projection=proj
    r=route(mode)
    net,tap=programs(tower,[r])
    # The graph replays addresses, not Python objects. Keep each projection alive.
    net[r].projection=proj
    return net[r],tap.get(3),sha(proj.weight.cpu().numpy().tobytes())


def product(p,rows,refs,stages,prior,fit,probe):
    side=next(iter(stages.values()))[0].side
    model=head(fit,p)
    tab=grid(side)
    if probe:
        rows=rows[:21]
    m=read(prior,p+".json")
    assert m["ids"][:len(rows)]==[r["id"] for r in rows] and m["refs"]==[r["id"] for r in refs]
    data=torch.stack([resize(device_rgb(load_rgb(r)),side) for r in refs+rows])
    out={};checks=[]
    with np.load(parent_file(prior,p+".npz")) as history:
        for j in (WHICH[:2] if probe else WHICH):
            kind,dy,dx=SHIFTS[j]
            assert kind=="mirror"
            batch=shift(data,kind,dy,dx)
            for label,(stage,tap,_) in stages.items():
                expired()
                ref,_,chosen=bank(stage,tap,batch[:8])
                results=[]
                for img in batch[8:]:
                    expired()
                    z,h,_=encode(stage,img)
                    results.append(observe(z,h,ref,tab))
                values=collect(results,side//14,model)
                prev=f"{j}."+("base" if j==0 else "QR")+"."
                stem=f"{label}.{j}."
                if label=="native":
                    np.testing.assert_array_equal(history[f"{j}.support"],chosen)
                    for a,v in values.items():
                        np.testing.assert_array_equal(v,history[prev+a][:len(rows)])
                old=history[prev+"s"][:len(rows)]
                oldix=history[prev+"ix"][:len(rows)]
                checks.append(dict(product=p,arm=label,shift=j,n=len(rows),same_score=int((values["s"]==old).sum()),
                                  delta_max=abs(values["s"]-old).max(),
                                  same_pair=int((values["ix"]==oldix).all(1).sum())))
                out.update({stem+k:v for k,v in values.items()})
                out[stem+"support"]=chosen
    save(p+".json",dict(ids=m["ids"][:len(rows)],refs=m["refs"]))
    np.savez_compressed(OUT/(p+".npz"),**out)
    print(p,len(rows),len(checks),flush=True)
    return checks


@torch.inference_mode()
def main():
    prior,source=parents()[:2]
    mode,group=sys.argv[1:3]
    cfg=read(prior)
    assert mode in MODES and cfg["modes"]==[mode] and not cfg["probe"] and cfg["source"]==source
    assert cfg["shifts"]==list(map(list,SHIFTS)) and not read(source)["probe"]
    probe="probe" in sys.argv
    layouts=tuple(WINDOWS) if probe else SETS[group]
    prepare(route(mode).side)
    tower=Small(cfg["asset"])
    base=tower.network.embeddings.patch_embeddings.projection
    jobs=sources(source)
    stages={k:experiment(tower,base,mode,k) for k in layouts}
    # Captures retain their own frozen buffers. Never run uncaptured forwards on the modified tower.
    assert len(set(s[-1] for s in stages.values()))==len(layouts)
    rows=[]
    for p,(items,refs) in jobs.items():
        rows+=product(p,items,refs,stages,prior,cfg["fit"],probe)
        if probe:
            break
    table("checks.csv",rows)
    save("summary.json",dict(anchor=prior,source=source,group=group,mode=mode,probe=probe,
        checks=len(rows),fit=cfg["fit"],asset=cfg["asset"],shifts=WHICH,weights={k:s[2] for k,s in stages.items()},
        peak_mib=torch.cuda.max_memory_allocated()/2**20,
        design="Fixed stride 14. Bilinear sampling folded into frozen patch weights. 18x18 with 2 normalized-zero border. "
               "Batch-1 encode. Same shift on eight support, sixteen fit and all dev images."))


if __name__=="__main__":
    main()
