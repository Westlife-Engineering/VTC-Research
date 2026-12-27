"""V04. Same local retrieval as H01 on square and approximately equal-area rectangles."""
import sys
import json
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from common import OUT,expired,save,paired
from scorecard import parents
from crossdata.records import V03,TAPS,samples,grids,LOCK
from roles.data import load_rgb
from engine import Engine,tensor_hash
from vision import prefix
from vision.grid import neighbors
from evidence.memory import reference_distance,pool,representation


def rectangular_start(e,rgb,h,w):
    im=rgb.resize((28*w,28*h),Image.Resampling.BICUBIC)
    batch=e.processor.image_processor(images=[im],return_tensors="pt")
    assert batch["image_grid_thw"].tolist()==[[1,2*h,2*w]]
    grid=batch["image_grid_thw"].to(e.device)
    x=e.vi.patch_embed(batch["pixel_values"].to(e.device,dtype=torch.float16))
    rot=e.vi.rot_pos_emb(grid)
    order,cu=e.vi.get_window_index(grid)
    assert x.shape==(4*h*w,1280) and len(order)==h*w
    win=torch.unique_consecutive(torch.tensor(cu,dtype=torch.int32,device=e.device))
    x=x.reshape(-1,4,1280)[order].reshape(-1,1280)
    rot=rot.reshape(h*w,4,-1)[order].reshape(len(x),-1)
    emb=torch.cat((rot,rot),dim=-1)
    full=torch.tensor([0,len(x)],device=e.device,dtype=torch.int32)
    return prefix.State(x,(emb.cos(),emb.sin()),win,full,order.argsort().to(e.device),0,h*28)


def features(e,rgb,h,w,verify=False):
    state=prefix.start(e,rgb,h*28) if h==w else rectangular_start(e,rgb,h,w)
    if verify:
        alt=rectangular_start(e,rgb,h,w)
    for t in TAPS:
        z=prefix.advance(e,state,t).raster()
        x=F.normalize(z.float(),dim=-1)
        if verify:
            assert torch.equal(z,prefix.advance(e,alt,t).raster())
            assert torch.equal(x,representation(z,"raw",w))
        yield t,x


def generate(e,shape,refs,queries,mode):
    h,w=shape
    ix=torch.arange(h*w,device=e.device)
    xy=torch.stack([ix//w,ix%w],dim=-1)
    far=(xy[None]-xy[:,None]).abs().amax(-1)>1
    if h==w:
        assert torch.equal(far,neighbors(w*28,e.device))
    arrays={t:[] for t in TAPS}
    for r in refs:
        expired()
        for t,x in features(e,load_rgb(r),h,w):
            arrays[t].append(x)
    bank={t:torch.stack(arrays.pop(t)) for t in TAPS}
    maps=[]
    records=[]
    with (OUT/(mode+".jsonl")).open("x") as f:
        for i,row in enumerate(queries):
            expired()
            out=[]
            for t,x in features(e,load_rgb(row),h,w,verify=(i==0 and h==w)):
                d=reference_distance(x,bank[t],far)
                y=d.amin(0).amax(-1)
                if i==0:
                    assert torch.equal(y,pool(d)[2])
                out.append(y)
            vec=torch.stack(out).cpu()
            assert vec.shape==(len(TAPS),h*w) and vec.isfinite().all()
            maps.append(vec.numpy())
            rec=dict(id=row["id"],depth=TAPS[-1],n=h*w,sha=tensor_hash(vec))
            records.append(rec)
            f.write(json.dumps(rec)+"\n")
            if i%20==0:
                print(mode,i,len(queries),torch.cuda.max_memory_allocated()/2**20,flush=True)
    paired(records,queries)
    np.save(OUT/(mode+".npy"),np.stack(maps),allow_pickle=False)
    return {str(t):tensor_hash(x) for t,x in bank.items()}


@torch.inference_mode()
def main():
    p=sys.argv[1]
    side=int(sys.argv[2])
    assert parents()==[V03]
    refs,queries=samples(p)
    grid=grids(refs[0],side)
    e=Engine()
    hashes={}
    for mode,shape in grid.items():
        hashes[mode]=generate(e,shape,refs,queries,mode)
    save("summary.json",dict(product=p,side=side,manifest_sha256=LOCK,grids=grid,layers=TAPS,
                              n=len(queries),ref=[r["id"] for r in refs],bank=hashes,depth=24,
                              peak_mib=torch.cuda.max_memory_allocated()/2**20,language=False,
                              verification="first square fit raster and H01 pooling bit exact"))


if __name__=="__main__":
    main()
