"""G04. Test an additive image-wide colour model suggested by the corner controls.

The original patch tensor is kept in fp32 until the requested shift. No
re-quantisation to bytes. Clip only at the sensor bounds. Compare original,
cancelling, and accentuating the measured input offset on the same bank/query.
"""
import json
import numpy as np
import torch
from PIL import Image

from common import OUT, expired, paired, parent_file, read_jsonl, save
from engine import Engine, tensor_hash
from evidence.memory import data, representation, reference_distance
from roles.data import load_rgb
from vision import prefix
from vision.grid import neighbors

ARMS = ("raw","corner","light","chroma","amplify","center","center_chroma","amplify_center","black")
SIDE = 392
GRID = SIDE//28


def anchors(rgb):
    a=np.asarray(rgb)
    assert a.shape==(1024,1024,3)
    edge=np.r_[:96,928:1024]
    return np.stack((a[edge[:,None],edge].mean((0,1)),a[256:768,256:768].mean((0,1))))


def components(delta):
    # Define brightness as mean across the three channels. Residual has zero channel sum.
    c,m=delta
    return np.stack((np.zeros(3),-c,np.full(3,-c.mean()),-c+c.mean(),c,-m,-m+m.mean(),m,np.zeros(3)))


@torch.inference_mode()
def main():
    source=json.loads((OUT/"config.json").read_text())["parent_run_ids"][0]
    h=json.loads(parent_file(source,"protocol.json").read_text())
    product=h["product"]
    ref,queries=data(product)
    assert h["side"]==SIDE and h["references"]==[r["id"] for r in ref]
    paired(read_jsonl(parent_file(source,"predictions.jsonl")),queries)
    original=np.load(parent_file(source,"maps.npy"),allow_pickle=False)[:,h["channels"].index("20.raw.eight")]
    images=[load_rgb(r) for r in ref]
    target=np.median(np.stack([anchors(rgb) for rgb in images]),axis=0)
    e=Engine()
    far=neighbors(SIDE,e.device)
    ip=e.processor.image_processor
    mean=torch.tensor(ip.image_mean,device=e.device,dtype=torch.float32)[None,:,None,None,None]
    std=torch.tensor(ip.image_std,device=e.device,dtype=torch.float32)[None,:,None,None,None]
    def encode(rgb):
        offset=anchors(rgb)-target
        shifts=components(offset)
        resized=rgb.resize((SIDE,SIDE),Image.Resampling.BICUBIC)
        b=ip(images=[resized],return_tensors="pt")
        grid=b["image_grid_thw"].to(e.device)
        patch=b["pixel_values"].to(e.device).view(-1,3,2,14,14)
        assert patch.dtype==torch.float32 and patch.shape[0]==4*GRID**2
        raw=255*(patch*std+mean)
        # Audit channel, duplicate-frame and input layout on every query.
        assert torch.equal(patch[:,:,0],patch[:,:,1])
        assert np.allclose(raw[0,:,0,0,0].cpu().numpy(),resized.getpixel((0,0)),rtol=0,atol=.0001)
        drop=raw.amax(1,keepdim=True)<32.5
        floor=-mean/std
        ceil=(1-mean)/std
        bank=[]
        effects=[]
        for arm,d in zip(ARMS,shifts,strict=True):
            expired()
            px=patch
            if arm=="black":
                px=torch.where(drop,floor,patch)
            elif arm!="raw":
                px=px+torch.tensor(d,dtype=torch.float32,device=e.device)[None,:,None,None,None]/(255*std)
                px=px.maximum(floor).minimum(ceil)
            q=px.view(len(px),-1).half()
            effects.append(float((q!=patch.view_as(q).half()).float().mean()))
            st=prefix.start_pixels(e,q,grid,SIDE)
            out=prefix.advance(e,st,20).raster()
            bank.append(representation(out,"raw",GRID))
        return torch.stack(bank),offset.tolist(),effects
    banks=torch.stack([encode(rgb)[0] for rgb in images],1)
    assert tensor_hash(banks[0])==h["bank_sha"]["20.raw"]
    save("design.json",dict(product=product,arms=ARMS,side=SIDE,target=target.tolist(),refs=h["references"],
                            depth=20,bank_sha=[tensor_hash(b) for b in banks],parent=source))
    responses=[]
    with (OUT/"predictions.jsonl").open("x") as f:
        for i,row in enumerate(queries):
            v,delta,effects=encode(load_rgb(row))
            d=torch.stack([reference_distance(x,bank,far).amin(0).amax(-1)
                           for x,bank in zip(v,banks,strict=True)]).cpu().numpy()
            assert np.array_equal(d[0],original[i]) and np.isfinite(d).all()
            responses.append(d)
            rec=dict(id=row["id"],product=product,role=row["role"],rgb_offset=delta,changed_fraction=effects,
                     vision_depth=20,k=0,side=SIDE)
            f.write(json.dumps(rec,allow_nan=False)+"\n")
            f.flush()
            if i%10==0:
                print(product,i,len(queries))
    np.save(OUT/"maps.npy",np.stack(responses),allow_pickle=False)
    save("summary.json",dict(product=product,queries=len(queries),original_equal=len(queries),arms=ARMS,
                              peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
