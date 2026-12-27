"""DINO1. Locked local DINOv2-S/14 with the same RGB and grid as M02."""
import hashlib
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoImageProcessor,Dinov2Model
from common import expired,save
from evidence.verify import groups
from roles.data import load_rgb
from scorecard import read,parents,table
from smalltower.assets import verify,ROOT,REPO,PIN,REV

TAPS=(3,6,9,11,12)


def digest(x):
    return hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


class Small:
    def __init__(self,asset,precision=torch.float16):
        assert torch.cuda.device_count()==1
        info=read(asset)
        assert info["model"]==REPO and info["revision"]==REV and info["location"]==str(ROOT)
        for k in PIN:
            assert verify(ROOT/k,k)["sha256"]==info["files"][k]["sha256"]
        assert torch.__version__=="2.5.1+cu118" and transformers.__version__=="4.51.3"
        torch.manual_seed(0)
        torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
        self.device="cuda:0"
        self.precision=precision
        self.processor=AutoImageProcessor.from_pretrained(ROOT,local_files_only=True,use_fast=False,
                            trust_remote_code=False)
        self.network,loading=Dinov2Model.from_pretrained(ROOT,local_files_only=True,use_safetensors=True,
                         attn_implementation="sdpa",output_loading_info=True,torch_dtype=torch.float32)
        assert not any(loading[k] for k in ("unexpected_keys","missing_keys","mismatched_keys","error_msgs")),loading
        self.network.to(device=self.device,dtype=precision).eval()
        cfg=self.network.config
        assert (cfg.hidden_size,cfg.patch_size,cfg.num_hidden_layers,cfg.num_attention_heads)==(384,14,12,6)
        assert cfg._attn_implementation=="sdpa" and len(self.network.encoder.layer)==12
        strip=np.stack([np.arange(256,dtype=np.uint8).reshape(16,16)]*3,-1)
        self.table=self.normal(Image.fromarray(strip)).flatten()
        self.offset=torch.arange(3,device=self.device)*256

    def normal(self,resized):
        x=self.processor(images=resized,return_tensors="pt",do_resize=False,do_center_crop=False)
        return x.pixel_values.to(device=self.device,dtype=self.precision)

    def resize(self,rgb,side):
        return rgb.resize((side,side),Image.Resampling.BICUBIC)

    def pixels(self,rgb,side):
        assert rgb.mode=="RGB" and side%14==0
        im=self.resize(rgb,side)
        a=torch.from_numpy(np.array(im,copy=True)).to(self.device)
        return self.normalize(a)

    def normalize(self,a):
        return self.table[a.long()+self.offset].permute(2,0,1).contiguous().unsqueeze(0)

    def tap(self,x,side):
        """Apply the same final LayerNorm and remove the class token."""
        g=side//28
        z=self.network.layernorm(x)[:,1:]
        assert z.shape==(1,4*g*g,384)
        return z.view(g,2,g,2,-1).permute(0,2,1,3,4).reshape(g*g,4,384)

    def features(self,rgb,side,taps=TAPS):
        px=self.pixels(rgb,side)
        return self.forward(px,side,taps)

    def forward(self,px,side,taps=TAPS):
        x=self.network.embeddings(px)
        result={}
        for k,layer in enumerate(self.network.encoder.layer,1):
            x=layer(x)[0]
            if k in taps:
                result[k]=self.tap(x,side)
            if k==max(taps):
                break
        return result


@torch.inference_mode()
def main():
    asset=parents()[0]
    rows=[groups(p)[0][0] for p in ("bottle_cap","usb_adaptor")]
    out=[];baselines={}
    for precision in (torch.float32,torch.float16):
        model=Small(asset,precision)
        for row in rows:
            im=load_rgb(row)
            for side in (392,672):
                expired()
                proc=model.normal(im.resize((side,side),Image.Resampling.BICUBIC))
                px=model.pixels(im,side)
                assert torch.equal(proc,px)
                native=model.network(pixel_values=px,output_hidden_states=True)
                result=model.features(im,side)
                g=side//28
                for k,y in result.items():
                    assert torch.equal(y,model.tap(native.hidden_states[k],side))
                    assert torch.isfinite(y).all()
                    raster=y.view(g,g,2,2,384).permute(0,2,1,3,4).reshape(1,-1,384)
                    if k==12:
                        assert torch.equal(raster,native.last_hidden_state[:,1:])
                    key=row["id"],side,k
                    if precision==torch.float32:
                        baselines[key]=raster
                    sim=F.cosine_similarity(raster.float(),baselines[key],dim=-1)
                    out.append(dict(id=row["id"],size=side,precision=str(precision),depth=k,patches=raster.shape[1],
                                    min_cosine=float(sim.min()),mean_cosine=float(sim.mean()),pixel_sha=digest(px),sha=digest(y)))
                print(row["id"],side,precision,out[-1]["min_cosine"])
    table("checks.csv",out)
    save("summary.json",dict(asset=asset,n=len(rows),checks=len(out),taps=TAPS,
         parameters=sum(x.numel() for x in model.network.parameters()),
         minimum=min(x["min_cosine"] for x in out),
         source="Transformers 4.51.3 Dinov2Model SDPA, pinned safetensors. Native hidden states verified at all taps.",
         resize="PIL bicubic square without cropping for matched M02 images. Pinned processor rescale and normalization.",
         peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
