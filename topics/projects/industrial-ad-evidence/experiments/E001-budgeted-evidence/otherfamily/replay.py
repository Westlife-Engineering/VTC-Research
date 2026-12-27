"""ME01. Unmodified LLaVA-1.5 native forward and replay on gpu39."""
import json
import subprocess
import sys

from otherfamily.assets import FAMILY, VISION, legacy, location, options, pinned
ENV = legacy()

import numpy as np
import torch
from PIL import Image
from llava.mm_utils import process_images
from llava.model.language_model.llava_llama import LlavaConfig, LlavaLlamaForCausalLM
from transformers import AutoTokenizer, CLIPImageProcessor, CLIPVisionModel

from binding.panel import CS, base, centers, edit, questions, rows
from common import OUT, expired, save, sha
from scorecard import parents, read


def digest(t):
    return sha(t.contiguous().detach().cpu().numpy().tobytes())


def layout(xy):
    # Project the 392-pixel square through CLIP's native 336 single-square input.
    # One 4x4 block per location, centered at the nearest CLIP patch boundary.
    def block(x,y):
        return np.arange(576).reshape(24,24)[y-2:y+2, x-2:x+2].ravel()
    (xl,y),(xr,yr) = np.rint(np.asarray(xy)*24/14).astype(int)
    assert y==yr and xl+xr==24
    dy = 7 if y<=12 else -7
    l,r = block(xl,y),block(xr,y)
    dl,dr = block(xl,y+dy),block(xr,y+dy)
    marks = np.concatenate([l,r])
    denied = np.concatenate([marks,dl,dr])
    assert len(set(denied))==64
    grid = np.arange(576).reshape(24,24)[::2,::2].ravel()
    pool = np.setdiff1d(grid,denied)
    assert len(pool)==128
    bg = pool[np.linspace(0,127,112).round().astype(int)]
    both = np.sort(np.r_[bg,l,r])
    swap = np.arange(576)
    swap[l],swap[r] = r,l
    return dict(full=np.arange(576), grid=grid, both=both, swap=swap[both],
                mask=np.isin(both,marks), neither=np.sort(np.r_[bg,dl,dr]))


def arms(lay, v, clean):
    for name in ("full","grid","both","neither"):
        i = lay[name]
        yield name,v[i],i,False
    i,j = lay["both"],lay["swap"]
    mean = v.float().reshape(12,2,12,2,-1).mean((1,3)).reshape(144,-1).half()
    yield "mean",mean,lay["grid"],False
    yield "compact",v[i],i,True
    yield "mean_compact",mean,lay["grid"],True
    yield "swap_xy",v[i],j,False
    yield "swap_content",v[j],i,False
    yield "swap_order",v[j],j,False
    yield "only_outside",torch.where(lay["mask"][:,None],clean[i],v[i]),i,False
    yield "only_local",torch.where(lay["mask"][:,None],v[i],clean[i]),i,False


class Native:
    def __init__(self, reference, qs):
        assert __debug__ and torch.cuda.device_count()==2
        torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
        freeze = subprocess.check_output([sys.executable,"-m","pip","freeze"])
        assert sha(freeze)==reference["freeze"]
        (OUT/"pip-freeze-effective.txt").write_bytes(freeze)
        self.receipt = pinned(False,reference["assets"])
        self.dev = torch.device("cuda:0")
        self.mapping = {"model.embed_tokens":0,"model.vision_tower":0,"model.mm_projector":0,
                        "model.norm":0,"lm_head":0,**{"model.layers."+str(i):int(i>=16) for i in range(32)}}
        cfg = LlavaConfig.from_pretrained(location(FAMILY),local_files_only=True)
        assert cfg.mm_vision_tower==VISION and cfg.image_aspect_ratio=="pad"
        assert cfg.mm_vision_select_feature=="patch" and cfg.mm_vision_select_layer==-2
        assert not cfg.mm_use_im_patch_token and not cfg.mm_use_im_start_end
        cfg.mm_vision_tower = location(VISION)
        m, info = LlavaLlamaForCausalLM.from_pretrained(
            location(FAMILY),config=cfg,torch_dtype=torch.float16,attn_implementation="sdpa",
            device_map=self.mapping,local_files_only=True,output_loading_info=True)
        assert not (info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]),info
        assert not any(k.startswith("model.mm_projector.") for k in info["unexpected_keys"])
        tower = m.get_vision_tower()
        assert not tower.is_loaded
        tower.image_processor = CLIPImageProcessor.from_pretrained(location(VISION),local_files_only=True)
        clip, info2 = CLIPVisionModel.from_pretrained(
            location(VISION),device_map={"":0},torch_dtype=torch.float16,local_files_only=True,output_loading_info=True)
        assert not (info2["missing_keys"] or info2["mismatched_keys"] or info2["error_msgs"]),info2
        save("loading.json",dict(llm=info,clip=info2))
        tower.vision_tower = clip.requires_grad_(False)
        tower.is_loaded = True
        self.processor = tower.image_processor
        self.model = m.eval()
        self.lm = m.get_model()
        assert m.config._attn_implementation=="sdpa" and len(self.lm.layers)==32
        assert len(clip.vision_model.encoder.layers)==24
        for k,t in m.named_parameters():
            loc, = [d for p,d in self.mapping.items() if k.startswith(p+".")]
            assert t.dtype==torch.half and t.device==torch.device("cuda",loc),k
        self.tok = AutoTokenizer.from_pretrained(location(FAMILY),use_fast=False,local_files_only=True)
        self.questions(qs)
        if qs==questions():
            assert self.opts==reference["choices"]
        self.checks = []
        self.calls = 0

    def questions(self, qs):
        self.qs = qs
        self.opts = [options(self.tok,q) for q in qs]
        self.tokens = [[int(i) for i, in o["suffix"]] for o in self.opts]
        self.tokix = torch.tensor(self.tokens,device=self.dev)
        self.prefix, = set(o["ids"].index(-200) for o in self.opts)
        self.text = [len(o["ids"])-1 for o in self.opts]
        self.ids = [torch.tensor([o["ids"]],device=self.dev) for o in self.opts]
        self.ref = []
        for t in self.ids:
            z = self.lm.embed_tokens(t[t!=-200])
            self.ref.append((z[:self.prefix],z[self.prefix:]))
        self.pack = {}

    def visual(self,image):
        pixels = process_images([image],self.processor,self.model.config).to(device=self.dev,dtype=torch.float16)
        assert pixels.shape==(1,3,336,336)
        v = self.model.encode_images(pixels)[0]
        assert v.shape==(576,4096) and v.dtype==torch.half and torch.isfinite(v).all()
        return pixels,v

    def feed(self,v,ix,compact):
        key = len(v),compact
        k,b,pre = len(v),len(self.ref),self.prefix
        if key not in self.pack:
            u = max(self.text)+k
            x = v.new_zeros((b,u,4096))
            pos = torch.arange(u,device=self.dev).expand(b,-1).clone()
            mask = torch.zeros_like(pos)
            for i,(before,after) in enumerate(self.ref):
                n = self.text[i]+k
                x[i,:pre] = before
                x[i,pre+k:n] = after
                if not compact:
                    pos[i,pre+k:n] += 576-k
                mask[i,:n] = 1
            self.pack[key] = x,pos,mask
        x,pos,mask = self.pack[key]
        x[:,pre:pre+k] = v
        if not compact:
            pos[:,pre:pre+k] = pre+ix
        return x,pos,mask

    def verify(self,name,pixels,x,pos,mask,z):
        for i in (0,6,11):
            n = int(mask[i].sum())
            m = self.model
            inputs = x[i:i+1,:n].clone()
            p = pos[i:i+1,:n].clone()
            single = m(inputs_embeds=inputs,position_ids=p,use_cache=False).logits[0,-1].float()
            if name=="full":
                native = m(input_ids=self.ids[i],images=pixels,use_cache=False).logits[0,-1].float()
                expected = m.prepare_inputs_labels_for_multimodal(
                    self.ids[i],None,None,None,None,pixels)[4]
                assert torch.equal(native,single) and torch.equal(expected,inputs)
                assert torch.equal(p[0],torch.arange(n,device=self.dev))
            delta = (single-z[i]).abs()
            self.checks.append(dict(name=name,q=i,b1=digest(single),native=name=="full",
                                    max=float(delta.max()),pair_error=float(delta[self.tokix[i]].max()),
                                    top_match=bool(single.argmax()==z[i].argmax()),length=n,
                                    position=digest(p),embeds=digest(inputs)))

    def answer(self,name,v,ix,compact,pixels):
        assert len(v)==len(ix)==(576 if name=="full" else 144)
        x,pos,mask = self.feed(v,ix,compact)
        out = self.lm(inputs_embeds=x,position_ids=pos,attention_mask=mask,use_cache=False)
        z = self.model.lm_head(out.last_hidden_state[torch.arange(len(x),device=self.dev),mask.sum(1)-1]).float()
        assert torch.isfinite(z).all()
        if self.calls<12 and name in ("full","compact","both","swap_xy"):
            self.verify(name,pixels,x,pos,mask,z)
        self.calls += 1
        return dict(k=len(v),pair=z.gather(1,self.tokix).tolist(),top=z.argmax(-1).tolist(),
                    mass=z.softmax(-1).gather(1,self.tokix).sum(-1).tolist(),
                    coords=digest(pos[:,self.prefix:self.prefix+len(v)]),content=digest(v))


@torch.inference_mode()
def main():
    prods, start, stop, sizes = sys.argv[1:]
    names = list(map(int,prods))
    ctrl = parents()[0]
    h = read(ctrl)
    e = Native(h,questions())
    count = 0
    with (OUT/"predictions.jsonl").open("x") as f:
        for r in rows(names,int(start),int(stop)):
            xy = centers(r)
            rgb = base(r)
            lay = {k:torch.as_tensor(a,device=e.dev) for k,a in layout(xy).items()}
            _,clean = e.visual(Image.fromarray(rgb))
            for size in sizes.split(","):
                for c,s in CS:
                    expired()
                    im = edit(rgb,xy,size,c,s)
                    pix,v = e.visual(im)
                    answers = {name:e.answer(name,w,ix,compact,pix) for name,w,ix,compact in arms(lay,v,clean)}
                    row = dict(id=r["id"],product=r["product"],group=r["group"],xy=xy,c=c,s=s,size=size,
                               rgb=sha(im.tobytes()),clean=digest(clean),pixels=digest(pix),arms=answers)
                    print(json.dumps(row,allow_nan=False,separators=(",",":")),file=f,flush=True)
                    count += 1
                    print(r["product"],size,count,e.calls)
    save("summary.json",dict(input=parents(),model="LLaVA7",map=e.mapping,env=ENV,freeze=h["freeze"],qs=e.qs,
                             tokens=e.tokens,text=e.text,names=names,start=int(start),stop=int(stop),side=336,
                             sizes=sizes.split(","),count=count,calls=e.calls,checks=e.checks,
                             peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__=="__main__":
    main()
