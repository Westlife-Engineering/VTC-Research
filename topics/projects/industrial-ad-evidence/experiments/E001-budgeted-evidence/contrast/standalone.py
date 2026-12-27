"""M02. Load the exact upstream visual tower from the checked-instructor tensors."""
import gc
import json
from pathlib import Path

import torch
from safetensors import safe_open
import transformers
from transformers import AutoConfig,AutoProcessor
from transformers.modeling_utils import no_init_weights
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel
from common import PRODUCTS,OUT,expired,product_rows,save
from engine import Engine,tensor_hash
from roles.data import load_rgb
from scorecard import parents,read
from contrast.assets import REVISIONS,directory,digest,lock
from vision import prefix


def check_files(run,name):
    report=read(run,"verified.json")
    assert report["lock"]==digest(lock()) and report["revisions"]==REVISIONS
    for path,item in report["files"][name].items():
        s=(directory(name)/path).stat()
        assert s.st_size==item["bytes"] and s.st_mtime_ns==item["mtime"]


class VisualOnly:
    def __init__(self,source,name):
        check_files(source,name)
        assert torch.__version__=="2.5.1+cu118" and transformers.__version__=="4.51.3"
        assert torch.cuda.device_count()==1
        torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
        self.device=torch.device("cuda:0")
        root=directory(name)
        self.processor=AutoProcessor.from_pretrained(root,local_files_only=True,use_fast=False)
        cfg=AutoConfig.from_pretrained(root,local_files_only=True).vision_config
        cfg._attn_implementation="sdpa"
        before=torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float16)
            with no_init_weights():
                module=Qwen2_5_VisionTransformerPretrainedModel(cfg)
        finally:
            torch.set_default_dtype(before)
        index=json.loads((root/"model.safetensors.index.json").read_bytes())["weight_map"]
        weights={k:v for k,v in index.items() if k.startswith("visual.")}
        assert set(module.state_dict())=={k[7:] for k in weights} and len(weights)==390
        # Copy from the original BF16 tensor to an FP16 parameter, preserving FP32 rotary buffers.
        target=module.state_dict()
        with torch.no_grad():
            for shard in sorted(set(weights.values())):
                with safe_open(str(root/shard),framework="pt",device="cpu") as f:
                    for key in sorted(k for k,v in weights.items() if v==shard):
                        val=f.get_tensor(key)
                        dst=target[key[7:]]
                        assert dst.shape==val.shape and dst.dtype==torch.float16 and val.dtype==torch.bfloat16
                        dst.copy_(val)
        self.vi=module.to(self.device).eval()
        assert self.vi.rotary_pos_emb.inv_freq.dtype==torch.float32
        assert all(t.dtype==torch.float16 and t.device==self.device for t in self.vi.parameters())
        assert len(self.vi.blocks)==32 and tuple(self.vi.fullatt_block_indexes)==(7,15,23,31)
        assert all(type(b.attn).__name__=="Qwen2_5_VLVisionSdpaAttention" for b in self.vi.blocks)


def inspect(e,rgb,side):
    state=prefix.start(e,rgb,side)
    results={str(d):tensor_hash(prefix.advance(e,state,d).raster()) for d in (8,16,18,20,23,24,32)}
    v=prefix.merger(e,state)
    px,grid=prefix.pixels(e,rgb,side)
    assert torch.equal(e.vi(px,grid),v)
    return dict(**results,merger=tensor_hash(v),width=v.shape[-1])


@torch.inference_mode()
def main():
    source=parents()[0]
    rows=[product_rows(p)[role][0] for p in PRODUCTS for role in ["ref","dev"]]
    rgb=[load_rgb(r) for r in rows]
    control={}
    official=Engine()
    for side in [392,672]:
        for row,im in zip(rows,rgb,strict=True):
            expired()
            p=official.prepare(im,side,taps=(8,16,18,20,23,24,32))
            control[row["id"],side]=dict(**{str(k):tensor_hash(v) for k,v in p["blocks"].items()},
                                         merger=tensor_hash(p["visual"]),width=p["visual"].shape[-1])
    del official,p
    gc.collect()
    torch.cuda.empty_cache()
    records=[]
    for name in ["3B","7B"]:
        e=VisualOnly(source,name)
        for side in [392,672]:
            for row,im in zip(rows,rgb,strict=True):
                expired()
                measured=inspect(e,im,side)
                if name=="3B":
                    assert control[row["id"],side]==measured
                else:
                    assert measured["width"]==3584
                records.append(dict(id=row["id"],side=side,model=name,hashes=measured))
        print(name,len(records))
        del e
        torch.cuda.empty_cache()
    save("checks.json",records)
    save("summary.json",dict(three_full_hook_matches=8,standalone_native_matches=16,
                              depths=[8,16,18,20,23,24,32],language=False,source=source))


if __name__=="__main__":
    main()
