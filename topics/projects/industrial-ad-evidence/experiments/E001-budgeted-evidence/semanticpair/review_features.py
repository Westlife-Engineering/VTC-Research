"""C16d. Cache the entire normalized low-resolution block-3 raster."""
import numpy as np
import torch
import torch.nn.functional as F
from common import OUT,save,expired,parent_file,sha
from scorecard import read,parents
from fastpixels import prepare,device_rgb
from evidence.verify import groups
from roles.data import load_rgb
from smalltower.encoder import Small
from smalltower.peaks import raster
from smalltower.check_peaks import Several
from smalltower.service import upload
from timing import observe
from subpatch.transfer import fetch
from semanticpair.score_box import P


@torch.inference_mode()
def main():
    asset,old,pixels=parents()[:3]
    assert read(pixels)["different"]["280"]["gpu"]==0
    cfg=read(old)
    counts={}
    with observe():
        prepare(280)
        model=Small(asset)
        prog=Several(model,280,(3,))
        perm=raster(torch.arange(400,device="cuda"),20)
        for p in P:
            rows,h,_,_=groups(p)
            ids=[r["id"] for r in rows+h]
            prev=cfg["index"][p]
            assert read(prev)["ids"]==ids==read(cfg["fixed"],p+".json")["ids"]
            with np.load(parent_file(cfg["fixed"],p+".npz")) as data:
                pair=fetch(data,"280b12",20)
            with np.load(parent_file(prev,p+".npz")) as data:
                check=data["280b12.features"][:,:,:384]
            x=np.lib.format.open_memmap(OUT/(p+".npy"),mode="w+",shape=(len(ids),400,384),dtype=np.float16)
            hashes=[]
            for i,r in enumerate(rows+h):
                expired()
                f,=upload(prog,device_rgb(load_rgb(r)))
                feature=F.normalize(f.float().view(-1,384),dim=-1)
                x[i]=feature.index_select(0,perm).half().cpu().numpy()
                assert np.array_equal(x[i,pair[i]],check[i]) and np.isfinite(x[i]).all()
                hashes.append(sha(x[i].tobytes()))
            x.flush()
            save(p+".json",dict(ids=ids,hashes=hashes,source=prev,shape=list(x.shape),dtype="float16",
                     roles=[r["role"] for r in rows+h],sha=sha(x.tobytes())))
            del x
            counts[p]=len(ids)
            print(p,len(ids),flush=True)
    assert sum(counts.values())==774
    save("summary.json",dict(asset=asset,job=old,pixels=pixels,sizes=counts,n=sum(counts.values()),side=280,
         layer=3,layout="C-order raster 20x20; block3 with terminal LayerNorm, normalize FP32, store FP16."))
if __name__=="__main__":
    main()
