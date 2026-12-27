"""OE00. Fixed MQT-LLaVA-7b and public query transformer, following E003."""
import importlib.util
from types import MethodType
from unittest.mock import patch
import sys

from mqtqa.assets import legacy,check,WEIGHTS,PROJ,COMPAT,VISION
ENV=legacy()

import torch
from safetensors import safe_open
from transformers import AutoTokenizer,CLIPImageProcessor,CLIPVisionModel
from llava.model.language_model.llava_llama import LlavaLlamaModel,LlavaConfig,LlavaLlamaForCausalLM
from llava.mm_utils import process_images
from common import save,sha
from scorecard import read


def module(path,key):
    spec=importlib.util.spec_from_file_location(key,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def digest(t):
    return sha(t.detach().cpu().contiguous().numpy().tobytes())


def audit_loaded(model,clip):
    data={}
    with safe_open(WEIGHTS/"model-00003-of-00003.safetensors",framework="pt",device="cpu") as sf:
        for prefix,m in (("model.query_abstractor.",model.query_abstractor),
                         ("model.vision_tower.vision_tower.",clip)):
            entries={k[len(prefix):]:k for k in sf.keys() if k.startswith(prefix)}
            current=m.state_dict()
            assert set(entries)==set(current),(set(current)-set(entries),set(entries)-set(current))
            counts={}
            count=0
            cast=0
            mx=0
            types=set()
            finite=True
            for k,name in entries.items():
                orig=sf.get_tensor(name)
                types.add(str(orig.dtype))
                active=current[k].detach().cpu()
                a,b=active.float(),orig.float()
                counts[k]=dict(dtype=str(orig.dtype),fp16=torch.equal(active,orig.half()),maxerr=float((a-b).abs().max()))
                count+=int(torch.equal(a,b))
                cast+=int(torch.equal(active.to(orig.dtype),orig))
                mx=max(mx,float((a-b).abs().max()))
                finite &= bool(active.isfinite().all())
            data[prefix]=dict(total=len(entries),equal=count,recast=cast,max_err=mx,finite=finite,types=sorted(types))
            assert finite
            if m is model.query_abstractor:
                save("projector.json",counts)
                assert len(counts)==13 and all(c["fp16"] for c in counts.values()),counts
    return data


class Model:
    def __init__(self,rid):
        h=read(rid)
        assert h["receipt"]==check(read(h["inputs"][0]),False)
        assert torch.cuda.device_count()==2 and __debug__
        torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
        device=torch.device("cuda:0")
        mapping={"model.embed_tokens":0,"model.vision_tower":0,"model.query_abstractor":0,
                "model.norm":0,"lm_head":0,**{"model.layers."+str(i):int(i>=16) for i in range(32)}}
        module(COMPAT,"e002_compat").patch_llava_transformers_compat()
        builder=module(PROJ,"upstream_mqt").build_matryoshka_query_transformer
        cfg=LlavaConfig.from_pretrained(str(WEIGHTS),local_files_only=True)
        assert cfg.mm_vision_tower==VISION and cfg.image_aspect_ratio=="pad"
        assert cfg.mm_vision_select_feature=="patch" and cfg.mm_vision_select_layer==-2
        assert cfg.query_abstractor_type=="matry_query" and cfg.mm_projector_type=="linear"
        assert not cfg.mm_use_im_patch_token and not cfg.mm_use_im_start_end
        cfg.mm_vision_tower=h["receipt"]["clip"]
        orig=LlavaLlamaModel.__init__
        def init(m,config):
            orig(m,config)
            del m.mm_projector
            m.query_abstractor=builder(config)
        with patch.object(LlavaLlamaModel,"__init__",init):
            m,info=LlavaLlamaForCausalLM.from_pretrained(
                str(WEIGHTS),config=cfg,torch_dtype=torch.float16,attn_implementation="sdpa",
                device_map=mapping,local_files_only=True,output_loading_info=True)
        assert not any(info[k] for k in ("missing_keys","mismatched_keys","error_msgs")),info
        assert all(k.startswith("model.vision_tower.") for k in info["unexpected_keys"])
        tower=m.get_vision_tower()
        assert not tower.is_loaded
        tower.image_processor=CLIPImageProcessor.from_pretrained(cfg.mm_vision_tower,local_files_only=True)
        clip,cinfo=CLIPVisionModel.from_pretrained(cfg.mm_vision_tower,device_map={"":0},torch_dtype=torch.float16,
                       local_files_only=True,output_loading_info=True)
        assert not any(cinfo[k] for k in ("missing_keys","mismatched_keys","error_msgs"))
        tower.vision_tower=clip.requires_grad_(False)
        tower.is_loaded=True
        self.model=m.eval()
        self.lm=m.get_model()
        self.head=m.lm_head
        self.tower=tower
        self.device=device
        self.proj=self.lm.query_abstractor
        self.tok=AutoTokenizer.from_pretrained(str(WEIGHTS),use_fast=False,local_files_only=True)
        assert self.tok.eos_token_id==2 and self.tok.pad_token_id==0
        self.k=256
        def encode(model,images):
            return model.get_model().query_abstractor(model.get_vision_tower()(images),num_visual_tokens=self.k)
        m.encode_images=MethodType(encode,m)
        assert self.proj.query.shape==(256,1024) and self.proj.proj.shape==(1024,4096)
        for k,t in m.named_parameters():
            loc,=[d for p,d in mapping.items() if k.startswith(p+".")]
            assert t.dtype==torch.half and t.device==torch.device("cuda",loc),k
        self.audit=audit_loaded(self.lm,clip)
        save("loading.json",dict(llm=info,clip=cinfo,audit=self.audit,device_map=mapping))
        print(self.audit,flush=True)

    def image(self,im):
        pixels=process_images([im],self.tower.image_processor,self.model.config).to(self.device,torch.float16)
        assert pixels.shape==(1,3,336,336)
        v=self.tower(pixels)
        assert v.shape==(1,576,1024)
        z={k:self.proj(v,num_visual_tokens=k)[0] for k in (64,144,256)}
        assert all(t.shape==(k,4096) and torch.isfinite(t).all() for k,t in z.items())
        return pixels,v,z
