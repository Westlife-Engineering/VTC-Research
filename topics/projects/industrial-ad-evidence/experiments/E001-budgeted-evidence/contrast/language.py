"""M03. Exact two-card quality path for the original FP16 7B checkpoint."""
import os
import torch
import transformers
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from common import PRODUCTS, expired, product_rows, save
from contrast.assets import directory, digest, lock
from contrast.standalone import check_files
from engine import Engine, IMAGE_TOKEN, TOKENS, PROMPT, answer, tensor_hash
from roles.data import load_rgb
from scorecard import parents,read


class Sharded(Engine):
    width = 3584

    def __init__(self,source):
        check_files(source,"7B")
        self.lock=digest(lock())
        assert __debug__ and torch.cuda.device_count()==2
        assert torch.__version__=="2.5.1+cu118" and transformers.__version__=="4.51.3"
        torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
        self.device=torch.device("cuda:0")
        self.mapping={"visual":0,"model.embed_tokens":0,"model.rotary_emb":0,
                      "model.norm":1,"lm_head":1}
        self.mapping.update({f"model.layers.{i}":int(i>=12) for i in range(28)})
        src=directory("7B")
        self.processor=AutoProcessor.from_pretrained(src,local_files_only=True,use_fast=False)
        self.model=Qwen2_5_VLForConditionalGeneration.from_pretrained(
            src,local_files_only=True,torch_dtype=torch.float16,attn_implementation="sdpa",
            device_map=self.mapping).eval()
        self.vi,self.lm=self.model.visual,self.model.model
        assert self.model.config.hidden_size==self.width and self.model.config.image_token_id==IMAGE_TOKEN
        assert len(self.vi.blocks)==32 and len(self.lm.layers)==28
        for k,w in self.model.named_parameters():
            tag=[v for m,v in self.mapping.items() if k.startswith(m+".")]
            assert len(tag)==1 and w.device==torch.device("cuda",tag[0]) and w.dtype==torch.float16
        assert all(type(b.attn).__name__=="Qwen2_5_VLVisionSdpaAttention" for b in self.vi.blocks)
        assert all(type(b.self_attn).__name__=="Qwen2_5_VLSdpaAttention" for b in self.lm.layers)
        self.tokenizer=self.processor.tokenizer
        assert tuple(self.tokenizer.encode(t,add_special_tokens=False) for t in ("Yes","No"))==([9454],[2753])
        self._inv={}
        self._last_first=None


def check(e,row,side):
    p=e.prepare(load_rgb(row),side,taps=(16,18,20,23,24,32))
    raw=e.tokenizer.encode(p["prompt_text"],add_special_tokens=False)
    for word,token in zip(("Yes","No"),TOKENS):
        assert e.tokenizer.encode(p["prompt_text"]+word,add_special_tokens=False)==raw+[token]
    trace={}
    def capture(module,args,kw):
        for key,name in zip(("pos","embeds","mask"),("position_ids","inputs_embeds","attention_mask")):
            trace[key+"_sha256"]=tensor_hash(kw[name])
    def size(module,args):
        trace["first_length"]=args[0].shape[1]
    handles=[e.lm.register_forward_pre_hook(capture,with_kwargs=True),e.lm.layers[0].register_forward_pre_hook(size)]
    try:
        direct=e.model(input_ids=p["ids"],attention_mask=p["mask"],pixel_values=p["pixels"],
                       image_grid_thw=p["grid"],use_cache=False).logits[0,-1]
    finally:
        for h in handles:
            h.remove()
    trace.update(**answer(direct),logits_sha256=tensor_hash(direct))
    replay=e.read(p,trace=True)
    print(row["product"],side,trace,replay)
    assert all(replay[k]==v for k,v in trace.items())
    assert p["text"]==37
    assert all(torch.isfinite(t).all() for t in [p["visual"],*p["blocks"].values()])
    ix=torch.arange(0,p["n"],4,device=e.device)
    low=e.read(p,p["visual"][ix],ix,trace=True)
    assert low["k"]==p["n"]//4
    return dict(id=row["id"],side=side,native=trace,replay=replay,selected=low,
                pixels=tensor_hash(p["pixels"]),visual=tensor_hash(p["visual"]),
                taps={i:tensor_hash(t) for i,t in p["blocks"].items()})


@torch.inference_mode()
def main():
    ctrl=parents()[0]
    source=read(ctrl)["source"]
    e=Sharded(source)
    checks=[]
    for side in (392,672):
        for p in PRODUCTS:
            expired()
            row=product_rows(p)["ref"][0]
            checks.append(check(e,row,side))
            save("checks.json",checks)
    save("summary.json",dict(model="7B",source=source,control=ctrl,prompt=PROMPT,lock=e.lock,
                             device_map=e.mapping,scope="quality only",n=len(checks),
                             peak_mib=[torch.cuda.max_memory_allocated(i)/2**20 for i in range(2)],
                             peer=torch.cuda.can_device_access_peer(0,1),
                             mask=os.environ["CUDA_VISIBLE_DEVICES"]))


if __name__=="__main__":
    main()
