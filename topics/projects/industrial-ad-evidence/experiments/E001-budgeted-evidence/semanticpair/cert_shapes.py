"""C15d. Compare each small-grid SGEMM extent with the full raster."""
import torch
import torch.nn.functional as F
import numpy as np
from common import expired,save
from fastpixels import prepare,device_rgb
from smalltower.stream import Program
from smalltower.service import upload
from smalltower.peaks import PeakBank
from smalltower.encoder import Small
from roles.data import load_rgb
from timing import observe
from scorecard import read,parents,table
from semanticpair.cert_plan import P,original
from semanticpair.cert_runtime import ROWS,run
from semanticpair.cert import readout


@torch.inference_mode()
def main():
    asset,source=parents()[:2]
    ds=read(read(source)["curve"])
    counts=[];errors=[]
    with observe():
        tower=Small(asset)
        prepare((336,))
        prog=Program(tower,336)
        for p in P:
            rows,refs,x,_,_=original(ds,p,336)
            feature=lambda r:upload(prog,device_rgb(load_rgb(r))).clone()
            bank=PeakBank(torch.stack([feature(v) for v in refs]),336,tile=4)
            for i,r in enumerate(rows[:24]):
                expired()
                f=feature(r)
                q=F.normalize(f.float().reshape(-1,384),dim=-1)
                d=bank.whole(q)
                old=x[i]
                assert np.array_equal(d.cpu().numpy()[ROWS[24]].reshape(24,24),old)
                u=bank.bound(q,4)
                for n in range(64,577,64):
                    idx=u.topk(n).indices
                    z=bank.whole(q.index_select(0,idx))-d.index_select(0,idx)
                    counts.append(dict(product=p,id=r["id"],n=n,neq=int((z!=0).sum()),err=float(z.abs().max())))
                for mode in ("p25","median"):
                    report,steps,dd,_=run(bank,f,"exact."+mode,0,avoid128=False)
                    check=readout(old,mode,None)
                    if report!=check:
                        ok=np.isfinite(dd)
                        errors.append(dict(product=p,id=r["id"],mode=mode,steps=steps,
                              err=float(np.max(np.abs(dd[ok]-old[ok]))),report=report,check=check))
            print(p,len(errors),flush=True)
    table("counts.csv",counts)
    for n in range(64,577,64):
        a=[x for x in counts if x["n"]==n]
        print(n,sum(x["neq"] for x in a),max(x["err"] for x in a))
    print(errors[:2])
    save("summary.json",dict(source=source,errors=errors,counts=len(counts)))

if __name__=="__main__":
    main()
