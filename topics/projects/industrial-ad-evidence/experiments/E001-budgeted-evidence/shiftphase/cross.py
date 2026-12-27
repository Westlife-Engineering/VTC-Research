"""D71b. Reference-only shifts, separate selection of query cells and final bank."""
import numpy as np
import torch
from common import OUT,expired,save,parent_file
from fastpixels import resize,prepare,device_rgb
from reexpand.dense import head
from reexpand.exit_depth import collect
from reexpand.folds import observe
from reexpand.stage import Route,programs
from roles.data import load_rgb
from scorecard import parents,read,table
from shiftphase.design import SHIFTS,sources
from shiftphase.extract import encode,shift,bank
from smalltower.encoder import Small
from subpatch.online import grid

INDICES=(0,1,2)

def product(p,rows,refs,source,model,stage,tap):
    assert read(source,p+".json")==dict(ids=[v["id"] for v in rows],refs=[v["id"] for v in refs])
    pixels=torch.stack([resize(device_rgb(load_rgb(r)),784) for r in refs+rows])
    banks={j:bank(stage,tap,shift(pixels[:8],*SHIFTS[j])) for j in INDICES}
    tab=grid(784)
    out={};checks=[]
    with np.load(parent_file(source,p+".npz")) as prior:
        for e,(_,template,support) in banks.items():
            label=f"{e}.R." if e else "0.base."
            np.testing.assert_array_equal(prior[f"{e}.support"],support)
            stage.early.copy_(template)
            out[f"{e}.support"]=support
            records={j:[] for j in banks}
            chosen=[]
            for q in pixels[8:]:
                expired()
                z,third,kept=encode(stage,q)
                chosen.append(kept.cpu().numpy().astype(np.uint16))
                for j,(b,_,_) in banks.items():
                    records[j].append(observe(z,third,b,tab))
            out[f"{e}.kept"]=np.stack(chosen)
            np.testing.assert_array_equal(prior[label+"kept"],out[f"{e}.kept"])
            for j,items in records.items():
                pack=collect(items,56,model)
                if e==j:
                    for k,v in pack.items():
                        np.testing.assert_array_equal(v,prior[label+k])
                out.update({f"{e}.{j}."+k:v for k,v in pack.items()})
                checks.append(dict(product=p,template=SHIFTS[e][2],bank=SHIFTS[j][2],count=len(items),
                                   checked=len(items) if e==j else 0))
            print(p,e,len(rows),flush=True)
    np.savez_compressed(OUT/(p+".npz"),**out)
    save(p+".json",dict(ids=[r["id"] for r in rows],refs=[r["id"] for r in refs]))
    return checks

@torch.inference_mode()
def main():
    first,_,_,source=parents()[:4]
    info=read(source)
    assert info["source"]==first and info["modes"]==["mean"] and not info["probe"]
    assert [SHIFTS[i] for i in INDICES]==[("mirror",0,0),("mirror",0,7),("mirror",0,-7)]
    prepare(784)
    r=Route(784,11,3,11,392,"mean")
    stages,taps=programs(Small(info["asset"]),[r])
    checks=[]
    for p,(rows,refs) in sources(first).items():
        checks.extend(product(p,rows,refs,source,head(info["fit"],p),stages[r],taps[3]))
    table("by.csv",checks)
    save("summary.json",dict(source=source,first=first,fit=info["fit"],asset=info["asset"],
         verified=sum(x["checked"] for x in checks),queries=sum(x["count"] for x in checks),
         peak_mib=torch.cuda.max_memory_allocated()/2**20))
if __name__=="__main__":
    main()
