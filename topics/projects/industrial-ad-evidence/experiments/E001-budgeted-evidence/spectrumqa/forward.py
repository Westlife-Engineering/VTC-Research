"""OP00 isolated upstream smoke and OP01 helper-only MF pilot."""
import json
import sys

from PIL import Image
import torch
import transformers
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from common import OUT, expired, save
from engine import Engine, tensor_hash, IMAGE_TOKEN
from multitask.panel import panel, rgb
from multitask.precision import recover
from multitask.vqa import template, Answer, turns
from scalespaceqa.grid import position
from scorecard import parents, read
from spectrumqa.pins import validated, PANEL

DENSE="B588"
SMALL="B392"
DCT="B_DCT"
ADAPT="F_DCT"


class Host:
    width=2048
    assemble=Engine.assemble
    inverse=Engine.inverse

    def __init__(self,arm):
        path,self.patch,self.crop=validated(parents()[1],arm)
        assert torch.cuda.device_count()==1 and __debug__
        assert transformers.__version__=="4.51.3" and torch.__version__=="2.5.1+cu118"
        torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
        self._inv={}
        self.repairs=[]
        self.device=torch.device("cuda:0")
        self.processor=AutoProcessor.from_pretrained(path,local_files_only=True,use_fast=False)
        self.tokenizer=self.processor.tokenizer
        self.model=Qwen2_5_VLForConditionalGeneration.from_pretrained(path,local_files_only=True,
            torch_dtype=torch.float16,attn_implementation="sdpa",device_map={"":self.device}).eval()
        self.vi,self.lm=self.model.visual,self.model.model
        assert all(t.dtype==torch.half and t.device==self.device for t in self.model.parameters())
        assert len(self.vi.blocks)==32 and len(self.lm.layers)==36
        assert all(type(b.attn).__name__=="Qwen2_5_VLVisionSdpaAttention" for b in self.vi.blocks)
        assert all(type(b.self_attn).__name__=="Qwen2_5_VLSdpaAttention" for b in self.lm.layers)
        assert self.model.config.image_token_id==IMAGE_TOKEN
        self.clean()

    def clean(self):
        assert not getattr(type(self.processor),"_fourier_compressor_patched",False)
        assert not getattr(self.vi,"_fourier_compressor_patched",False)


def crop_checked(e,vis,grid):
    assert grid.tolist()==[[1,42,42]] and vis.shape==(441,2048)
    if not torch.isfinite(vis).all():
        raise ValueError("Nonfinite rows before DCT")
    v,shape=e.crop(vis,grid[0],ratio=2/3,norm="ortho")
    assert shape==(14,14) and v.shape==(196,2048) and v.dtype==vis.dtype
    assert torch.isfinite(v).all() and grid.tolist()==[[1,42,42]]
    return v


def encode(e,row,side):
    e.clean()
    im=rgb(row).resize((side,side),Image.Resampling.BICUBIC)
    pack=e.processor.image_processor(images=[im],return_tensors="pt")
    grid=pack["image_grid_thw"].to(e.device)
    px=pack["pixel_values"].to(e.device,torch.half)
    n=(side//28)**2
    assert grid.tolist()==[[1,side//14,side//14]] and px.shape==(4*n,1176)
    v=e.vi(px,grid_thw=grid.clone())
    assert v.shape==(n,2048)
    if not torch.isfinite(v).all():
        assert side==588
        print("nonfinite",row["id"],v.shape,(~torch.isfinite(v).all(-1)).nonzero().flatten().tolist())
        stats={}
        def probe(i):
            def watch(module,args,out):
                stats[i]=int((~torch.isfinite(out)).sum())
            return watch
        h=[b.register_forward_hook(probe(i)) for i,b in enumerate(e.vi.blocks)]
        keep={}
        def keep16(m,args,out):
            keep[16]=out
        h.append(e.vi.blocks[15].register_forward_hook(keep16))
        try:
            replay=e.vi(px,grid_thw=grid.clone())
        finally:
            for handle in h:
                handle.remove()
        print("bad counts by block",stats)
        assert len(stats)==32 and not any(stats[i] for i in range(31)) and stats[31]>0
        assert torch.equal(torch.isfinite(v),torch.isfinite(replay))
        bad=dict(visual=v,pixels=px,grid=grid,blocks=keep,side=side)
        audit=recover(e,bad)
        v=bad["visual"]
        assert torch.isfinite(v).all()
        print("repaired",audit)
        e.repairs.append(dict(id=row["id"],stats=stats,audit=audit))
    return im,dict(n=n,grid=grid,pixels=px),v


def inputs(e,row,im,p,v,compressed=False):
    if compressed:
        v=crop_checked(e,v,p["grid"])
        p=dict(p,n=196,grid=p["grid"].new_tensor([[1,28,28]]))
    ts=[template(e,p,im,q["prompt"],smoke=not compressed) for q in row["questions"]]
    ix=torch.arange(p["n"],device=e.device)
    for t in ts:
        assert torch.equal(t["pos"][:,0],position(t,ix,28*int(p["n"]**0.5)))
    return p,ts,v,ix


def describe(p,ts,v):
    return dict(grid=p["grid"].tolist()[0],pixels=tensor_hash(p["pixels"]),rows=len(v),
                visual=tensor_hash(v),pos=[tensor_hash(t["pos"]) for t in ts],
                text=[t["text"] for t in ts],template=[t["template"] for t in ts],
                ids=[tensor_hash(t["ids"]) for t in ts],
                rms=float(v.float().square().mean().sqrt()))


def smoke(e,row):
    im,old,vis=encode(e,row,588)
    p,ts,v,ix=inputs(e,row,im,old,vis,True)
    t=ts[0]
    rd=Answer(e)
    raw=rd.run(p,[t],v,ix,"helper",check=(0,))[0]
    logits=e.model(**e.assemble(t,v,ix)).logits[0,-1].clone()
    assert torch.isfinite(logits).all()
    e.patch(e.model,e.processor,ratio=2/3,norm="ortho")
    assert e.vi._fourier_compressor_patched and type(e.processor)._fourier_compressor_patched
    txt=e.processor.apply_chat_template(turns(im,row["questions"][0]["prompt"]),
                    tokenize=False,add_generation_prompt=True,add_vision_id=False)
    batch=e.processor(text=[txt],images=[im],return_tensors="pt")
    assert torch.equal(batch["pixel_values"].to(e.device,torch.half),old["pixels"])
    assert torch.equal(batch["input_ids"].to(e.device),t["ids"])
    assert torch.equal(batch["attention_mask"].to(e.device),t["mask"])
    assert torch.equal(batch["image_grid_thw"].to(e.device),old["grid"])
    fresh=lambda:{k:x.to(e.device).clone() for k,x in batch.items()}
    b=fresh()
    captures=[]
    def first(m,args,kw):
        assert torch.equal(args[0][0,t["prefix"]:t["prefix"]+196],v)
        assert torch.equal(kw["position_ids"],t["pos"])
        captures.append(args[0].shape[1])
    def before_crop(m,args,out):
        assert out.shape==vis.shape and torch.isfinite(out).all()
    hooks=[e.lm.layers[0].register_forward_pre_hook(first,with_kwargs=True),
           e.vi.merger.register_forward_hook(before_crop)]
    try:
        z=e.model(**b,use_cache=False).logits[0,-1]
    finally:
        for h in hooks:
            h.remove()
    assert captures==[t["ids"].shape[1]] and torch.equal(b["image_grid_thw"],p["grid"])
    assert torch.equal(z,logits)
    # Override checkpoint-specific generation priors, matching MF's raw argmax.
    gen=e.model.generate(**fresh(),max_new_tokens=8,do_sample=False,repetition_penalty=1.,
                         temperature=None,top_k=None,top_p=None,use_cache=True)
    actual=gen[0,t["ids"].shape[1]:].tolist()
    print("direct",actual,"helper",raw["tokens"])
    assert actual==raw["tokens"]
    return dict(official=True,id=row["id"],q=row["questions"][0]["id"],image=row["sha256"],
                arm=describe(p,ts,v),before=tensor_hash(vis),checks=rd.checks,
                capture=captures,logits=tensor_hash(z),helper=raw,generation=actual)


@torch.inference_mode()
def main():
    mode,=sys.argv[1:]
    assert mode in {"smoke","base","adapted"} and parents()[0]==PANEL
    rows=panel(PANEL,"pilot")
    if mode=="smoke":
        e=Host("adapted")
        save("summary.json",dict(**smoke(e,rows[0]),parents=parents()))
        return
    assert read(parents()[2])["official"]
    e=Host(mode)
    rd=Answer(e)
    with (OUT/"answers.jsonl").open("x") as f:
        for j,row in enumerate(rows):
            expired()
            rec=dict(id=row["id"],image=row["sha256"],questions=[q["id"] for q in row["questions"]],arms={})
            for side in ((392,588) if mode=="base" else (588,)):
                im,old,vis=encode(e,row,side)
                for arm in ((SMALL,) if side==392 else ((DENSE,DCT) if mode=="base" else (ADAPT,))):
                    p,ts,v,ix=inputs(e,row,im,old,vis,arm in {DCT,ADAPT})
                    check=(0,len(ts)-1) if not j else ()
                    name="full" if arm in {SMALL,DENSE} else arm
                    record=describe(p,ts,v)
                    record["before"]=tensor_hash(vis)
                    record["answers"]=rd.run(p,ts,v,ix,name,check=check)
                    rec["arms"][arm]=record
            print(json.dumps(rec,separators=(",",":"),allow_nan=False),file=f,flush=True)
            print(mode,j+1,len(rows))
    e.clean()
    save("summary.json",dict(parents=parents(),mode=mode,checks=rd.checks,calls=rd.calls,tokens=rd.ids,
         peak=torch.cuda.max_memory_allocated(),repairs=e.repairs,n=len(rows),questions=sum(len(r["questions"]) for r in rows)))


if __name__=="__main__":
    main()
