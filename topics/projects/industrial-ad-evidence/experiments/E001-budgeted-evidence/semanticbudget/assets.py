"""OS00. Read the existing CLIP asset in the same effective environment as LLaVA/ME."""
import json
import subprocess
import sys
import time

from otherfamily.assets import VISION,location,legacy,pinned
ENV = legacy()

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import CLIPImageProcessor,CLIPModel,CLIPTokenizer,CLIPVisionModel

from common import OUT,expired,save,sha
from handbook.panel import CHAPTERS,TITLES,entries,retrieve
from semanticbudget.groups import LEVELS,counts
from semanticbudget.tail import Last
from scorecard import parents,read

STYLES = ("title","entry","linked")


def digest(x):
    return sha(x.contiguous().cpu().numpy().tobytes())


def titles():
    book = entries()
    prompts = []
    for mode in STYLES:
        for c,pair in CHAPTERS.items():
            for t in pair:
                title = "a photo of a "+c+" with a defect: "+TITLES[t]+"."
                sentence = book[t]["sentence"]
                prompts.append({"title":title,"entry":sentence,"linked":title+" "+sentence}[mode])
    return prompts


class Clip:
    def __init__(self,asset):
        ref = read(asset)
        assert torch.cuda.device_count()==1
        torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        freeze = subprocess.check_output([sys.executable,"-m","pip","freeze"])
        assert sha(freeze)==ref["freeze"]
        (OUT/"pip-freeze-effective.txt").write_bytes(freeze)
        self.check = pinned(False,ref["assets"])
        p = location(VISION)
        self.processor = CLIPImageProcessor.from_pretrained(p,local_files_only=True)
        self.model,info = CLIPModel.from_pretrained(p,local_files_only=True,torch_dtype=torch.float16,output_loading_info=True)
        assert not (info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]),info
        save("loading.json",info)
        self.model = self.model.cuda().eval().requires_grad_(False)
        self.last = Last(self.model)
        self.freeze = ref["freeze"]
        tok = CLIPTokenizer.from_pretrained(p,local_files_only=True)
        self.labels = titles()
        words = tok(self.labels,padding=True,return_tensors="pt").to("cuda")
        assert len(set(self.labels))==48 and words.input_ids.shape[1]<=77
        self.text = F.normalize(self.model.get_text_features(**words).float(),dim=1)
        assert self.text.isfinite().all() and self.text.shape==(48,768)
        self.text_hash = digest(self.text)
        self.prompts_hash = digest(words.input_ids)
        self.words = words
        self.length = words.attention_mask.sum(1).tolist()
        self.pair = self.text.reshape(3,8,2,768)
        self.delta = self.pair[:,:,0]-self.pair[:,:,1]

    def picture(self,r):
        from multitask.panel import rgb
        image = rgb(r).resize((392,392),Image.Resampling.BICUBIC)
        pixels = self.processor(images=[image],return_tensors="pt")["pixel_values"].cuda().half()
        assert pixels.shape==(1,3,336,336)
        out = self.model.vision_model(pixel_values=pixels,output_hidden_states=True)
        x = out.hidden_states[-2][0]
        self.last.summary(x)
        native = F.normalize(self.model.visual_projection(out.pooler_output)[0].float(),dim=0)
        return image,pixels,x,native


@torch.inference_mode()
def main():
    ids = parents()
    e = Clip(ids[1])
    inputs,_,_ = retrieve(ids[0])
    clone = CLIPVisionModel.from_pretrained(location(VISION),local_files_only=True,torch_dtype=torch.float16).cuda().eval()
    checks = []
    rng = np.random.default_rng(14)
    levels = [np.full(36,k) for k in (2,1,0)]+[rng.permutation(LEVELS) for _ in range(3)]
    for i,c in enumerate(CHAPTERS):
        expired()
        r = next(j for j in inputs if j["category"]==c and j["split"]=="pilot")
        im,pix,x,native = e.picture(r)
        original = clone(pixel_values=pix,output_hidden_states=True)
        assert torch.equal(original.hidden_states[-2][0],x)
        out = e.model(pixel_values=pix,**e.words)
        sim = (native@e.text.T)*e.model.logit_scale.exp().float()
        diff = (out.logits_per_image[0].float()-sim).abs().max().item()
        assert diff<.2
        recon = e.last.mix(levels)
        for j,t in enumerate(levels):
            exact = e.last.direct(x,t)
            err = float((exact-recon[j]).abs().max())
            assert err<2e-5
            gap = float((e.delta@(exact-recon[j])).abs().max())
            checks.append(dict(category=c,condition=j,rows=int(counts(t)),tail_max=err,gap_max=gap,
                     full_half=float((native-recon[0]).abs().max()),logit_max=diff))
        print(c,i,diff,max(v["tail_max"] for v in checks),flush=True)
    from scorecard import table
    table("audit.csv",checks)
    save("summary.json",dict(inputs=ids,env=ENV,freeze=e.freeze,model=VISION,conditions=len(levels),pictures=len(CHAPTERS),
          text=e.text_hash,prompts=e.prompts_hash,length=e.length,native_max=max(v["full_half"] for v in checks),
          maxerr=max(v["tail_max"] for v in checks),peak=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    main()
