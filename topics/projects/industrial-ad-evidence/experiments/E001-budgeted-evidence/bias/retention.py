"""G07. Can the compressed LM still transport a swapped piece of local evidence?

Pair-level *mechanism* experiment. The symmetric window choice sees two images.
Only four rows are exchanged at the merger. The other 45 selected rows, all
coordinates, row ordering and text are fixed for each counterfactual.
"""
import json
import numpy as np
import torch
from common import OUT,expired,parent_file,read_jsonl,save
from engine import Engine
from evidence.verify import load_map
from roles.data import load_rgb
from scorecard import parents,read
from bias.exchange import SIDE,G,propose,pair_table


def common_rows(hot,mirror):
    # Deterministic farthest-first subsample. Depends on coordinates only, symmetric.
    pos=np.indices((G,G)).reshape(2,-1).T
    forbidden=sorted(set(hot)|set(mirror))
    assert len(forbidden)==8
    d=((pos[:,None]-pos[None,:])**2).sum(-1)
    closest=d[:,forbidden].min(-1)
    chosen=[]
    for _ in range(45):
        i=int(closest.argmax())
        assert closest[i]>0
        chosen.append(i)
        closest=np.minimum(closest,d[:,i])
    return sorted(chosen)


def indices(windows):
    common=common_rows(windows["hot"],windows["mirror"])
    out={}
    for content,keys in windows.items():
        for pos,coords in windows.items():
            # Interleave in source order only in the raster control. The paired
            # factorial test appends four rows last to hold chronology fixed.
            out[f"{content}.{pos}"]=(common+keys,common+coords)
        out[f"{content}.raster"]=(sorted(common+keys),sorted(common+keys))
    return common,out


@torch.inference_mode()
def main():
    run=parents()[0]
    cfg=read(run,"design.json")
    p,side,rows,h,g,names,maps=load_map(cfg["source"])
    assert p==cfg["product"] and side==392
    heat=maps[:,names.index("16.raw.eight")]
    order=rows+h
    obs=read_jsonl(parent_file(run,"predictions.jsonl"))
    pairs=pair_table(rows,h,g)
    e=Engine()
    def readout(q,v,c):
        y=e.read(q,v,c)
        assert y["k"]==49 and y["text"]==37 and y["first_length"]==86
        return y["score"]
    save("design.json",dict(source=run,product=p,side=392,k=49,n=196,transport="merger row swap",
                            control="common 45, last 4 content x coordinate, plus raster",pairs=len(pairs)))
    with (OUT/"predictions.jsonl").open("x") as f:
        for i,((kind,ia,ib),old) in enumerate(zip(pairs,obs,strict=True)):
            expired()
            assert (kind,order[ia]["id"],order[ib]["id"])==(old["kind"],old["a"],old["b"])
            windows,shift=propose(heat[ia],heat[ib])
            assert windows==old["windows"]
            common,index=indices(windows)
            a,b=[e.prepare(load_rgb(order[j]),SIDE) for j in (ia,ib)]
            assert torch.equal(a["pos"],b["pos"])
            entries={}
            for j,(q,r) in enumerate([(a,b),(b,a)]):
                assert e.read(q)["score"]==old["raw"][j]["lm"]
                for key,(rowsrc,coords) in index.items():
                    region=key.split(".")[0]
                    ix=torch.tensor(rowsrc,device=e.device)
                    cy=torch.tensor(coords,device=e.device)
                    assert len(set(rowsrc))==len(set(coords))==49
                    src=q["visual"][ix]
                    donor=r["visual"][ix]
                    which=torch.tensor([k in windows[region] for k in rowsrc],device=e.device)
                    mixed=torch.where(which[:,None],donor,src)
                    assert int(which.sum())==4
                    entries.setdefault(key,[]).append([readout(q,src,cy),readout(q,mixed,cy)])
                    if i==0:
                        # The alternate window is fully absent for each region.
                        alternate="mirror" if region=="hot" else "hot"
                        full=q["visual"].clone()
                        full[windows[alternate]]=r["visual"][windows[alternate]]
                        assert torch.equal(full[ix],src)
            rec=dict(i=i,kind=kind,a=old["a"],b=old["b"],common=common,windows=windows,scores=entries)
            f.write(json.dumps(rec,allow_nan=False)+"\n")
            f.flush()
            if i%10==0:
                print(p,i,len(pairs))
    save("summary.json",dict(product=p,pairs=len(pairs),K=49,N=196,calls=len(pairs)*26,
                              full_checks=2*len(pairs),peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
