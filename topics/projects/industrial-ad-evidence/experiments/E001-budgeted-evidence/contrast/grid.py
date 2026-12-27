"""M02. Compare 3B and 7B visual prefixes, with identical RGB, bank and support."""
import argparse
import json
import numpy as np
import torch
import torch.nn.functional as F

from common import PRODUCTS,EXPAND,OUT,expired,save,sha
from contrast.standalone import VisualOnly
from evidence.verify import load_map,groups
from roles.data import load_rgb
from scorecard import parents,read
from synth.blocked import BlockBank
from vision import prefix

DEPTHS=(8,12,16,17,18,20,23,24,28,32)
KEYS=[f"b{k}" for k in DEPTHS]+["merger"]


def encode(e,row,side):
    st=prefix.start(e,load_rgb(row),side)
    data=[prefix.advance(e,st,k).raster() for k in DEPTHS]
    data.append(prefix.merger(e,st)[:,None,:])
    return data


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("size",choices=["3B","7B"])
    a=ap.parse_args()
    ctrl,h01=parents()[:2]
    source=read(ctrl)["source"]
    p,side,rows,h,g,names,before=load_map(h01)
    refs=groups(p)[3]
    e=VisualOnly(source,a.size)
    original=[encode(e,r,side) for r in refs]
    banks=[]
    for tensors in zip(*original,strict=True):
        z=F.normalize(torch.stack(tensors).float(),dim=-1)
        banks.append(BlockBank(z,7 if side==392 else 4))
    del original,z,tensors
    save("design.json",dict(size=a.size,side=side,product=p,keys=KEYS,depths=DEPTHS,
                            references=[r["id"] for r in refs],check=ctrl,base=h01,language=False,
                            bank_bytes=sum(v.size_bytes for v in banks),blocks="first 32 visual, no LM"))
    maps=[];norm=[]
    peak=0.
    with (OUT/"predictions.jsonl").open("x") as f:
        for i,row in enumerate(rows+h):
            expired()
            v=encode(e,row,side)
            response=torch.stack([bank(q) for bank,q in zip(banks,v,strict=True)]).cpu().numpy()
            stats=torch.stack([q.float().norm(dim=-1).flatten() for q in v[:-1]])
            assert torch.isfinite(stats).all() and np.isfinite(response).all()
            maps.append(response)
            norm.append(stats.cpu().numpy())
            if a.size=="3B":
                for k in (16,20,24):
                    diff=abs(before[i,names.index(f"{k}.raw.eight")]-response[DEPTHS.index(k)])
                    peak=max(peak,float(diff.max()))
                    assert peak==0
            rec=dict(id=row["id"],role=row["role"],product=p,sample_hash=sha(response.tobytes()))
            f.write(json.dumps(rec)+"\n")
            f.flush()
            if i%20==0:
                print(a.size,p,side,i,len(rows+h))
    np.savez(OUT/"arrays.npz",maps=np.stack(maps),norms=np.stack(norm))
    save("summary.json",dict(size=a.size,product=p,side=side,n=len(rows+h),keys=KEYS,peak_error=peak if a.size=="3B" else None,
                              peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
