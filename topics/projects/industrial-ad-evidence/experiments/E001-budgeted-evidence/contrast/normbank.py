"""H06. Original eight-reference norms; the other sixteen only fit a cut."""
import sys
import json
import torch
import numpy as np
from common import OUT,expired,save,sha
from contrast.score import P,DEPTHS,load
from contrast.standalone import VisualOnly
from evidence.verify import groups
from scorecard import parents,read
from roles.data import load_rgb
from vision import prefix


@torch.inference_mode()
def main():
    model=sys.argv[1]
    root,ctrl=parents()[:2]
    idx=read(root)["index"]
    e=VisualOnly(read(ctrl)["source"],model)
    refs={};checks={}
    with (OUT/"predictions.jsonl").open("x") as f:
        for p in P:
            rows,h,g,ref=groups(p)
            refs[p]=[r["id"] for r in ref]
            for side in (392,672):
                expired()
                prod,s,size,rs,hs,_,maps,norms=load(idx[p][str(side)][model])
                assert (prod,s,size)==(p,side,model) and rows+h==rs+hs
                data=[]
                for i,r in enumerate([rows[0]]+ref):
                    st=prefix.start(e,load_rgb(r),side)
                    v=torch.stack([prefix.advance(e,st,k).raster().float().norm(dim=-1).flatten()
                                  for k in DEPTHS]).cpu().numpy()
                    if i==0:
                        assert np.array_equal(v,norms[0])
                        checks[f"{p}.{side}"]=sha(v.tobytes())
                    else:
                        rec=dict(id=r["id"],side=side,role=r["role"],product=p,norm=sha(v.tobytes()))
                        f.write(json.dumps(rec)+"\n")
                        data.append(v)
                assert len(data)==8
                np.save(OUT/f"{p}-{side}.npy",np.stack(data))
                f.flush()
                print(model,p,side,len(data))
    save("summary.json",dict(size=model,refs=refs,depths=DEPTHS,checks=checks,root=root,
                             rows=len(P)*8*2,peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
