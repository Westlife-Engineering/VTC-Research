"""NI01. LLaVA native two-card prefill. Preserve the MU prompt pair."""
import json
import sys
import time

# Enter the upstream environment before torch, transformers or the content module.
from crossmass.replay import ABC,ENV,Native,PROMPT,digest,output
from PIL import Image
import torch
from common import OUT,expired,parent_file,read_jsonl,save,sha
from crossdensity.content import versions
from crossdensity.layout import ARMS,SEED,jobs
from multitask.panel import rgb
from scorecard import parents,read


def single(e,pix,x,pos,pad,z,full):
    checks=[]
    for i in range(2):
        n=int(pad[i].sum())
        inp=x[i:i+1,:n].clone()
        p=pos[i:i+1,:n].clone()
        m=e.model
        w=m(inputs_embeds=inp,position_ids=p,use_cache=False).logits[0,-1].float()
        if full:
            assert torch.equal(p[0],torch.arange(n,device=e.dev))
            t=m.prepare_inputs_labels_for_multimodal(e.ids[i],None,None,None,None,pix)[4]
            assert torch.equal(inp,t)
            official=m(input_ids=e.ids[i],images=pix,use_cache=False).logits[0,-1].float()
            assert torch.equal(official,w)
        err=(w-z[i]).abs()
        checks.append(dict(max=float(err.max()),pair=float(err[e.tokix[i]].max()),
                           top=int(w.argmax()==z[i].argmax()),digest=digest(w),
                           scores=w[e.tokix[i]].tolist(),token=int(w.argmax())))
    return checks


def run_image(e,row,lay,check):
    im=rgb(row).resize((392,392),Image.Resampling.BICUBIC)
    pix,v=e.visual(im)
    arms={}
    audits={}
    for base,val,ix in versions(v,lay):
        for compact in ((False,) if base=="full" else (False,True)):
            name=("tight_" if compact else "")+base
            x,pos,pad=e.feed(val,ix,compact)
            seq=torch.arange(len(ix),device=e.dev) if compact else ix
            pre=e.prefix
            assert (pos[:,pre:pre+len(ix)]==pre+seq[None]).all()
            for i,t in enumerate(e.text):
                assert pad[i].sum()==t+len(ix)
                assert torch.equal(x[i,pre:pre+len(ix)],val)
                assert torch.equal(x[i,:pre],e.ref[i][0]) and torch.equal(x[i,pre+len(ix):t+len(ix)],e.ref[i][1])
                offset=len(ix) if compact else 576
                assert torch.equal(pos[i,pre+len(ix):t+len(ix)],torch.arange(pre,t,device=e.dev)+offset)
            z=output(e,x,pos,pad)
            assert torch.isfinite(z).all()
            if check:
                audits[name]=single(e,pix,x,pos,pad,z,name=="full")
            arms[name]=dict(content=digest(val),pos=digest(pos),ix=ix.tolist(),top=z.argmax(-1).tolist(),
                            scores=z.gather(1,e.tokix).tolist(),mass=z.softmax(-1).gather(1,e.tokix[:,:4]).sum(-1).tolist())
    assert set(arms)==set(ARMS)
    return dict(image=row["sha256"],rgb=sha(im.tobytes()),pixels=digest(pix),arms=arms,audits=audits)


@torch.inference_mode()
def main():
    frozen,assets,mv,_,layout=parents()[:5]
    part=sys.argv[1]
    assert part in ("pilot","rest")
    pilot=part=="pilot"
    config=read(assets)
    ref=read(mv)
    assert ref["inputs"][0]==assets and ref["freeze"]==config["freeze"] and ref["prompt"]==PROMPT
    assert read(layout)["seed"]==SEED and sha(parent_file(layout,"layout.jsonl").read_bytes())==read(layout)["digest"]
    designs=read_jsonl(parent_file(layout,"layout.jsonl"))
    e=None
    count=0
    checked=set()
    start=time.monotonic()
    with (OUT/"density.jsonl").open("x") as f:
        for (d,rs),ld in zip(jobs(frozen),designs,strict=True):
            assert ld["uid"]==d["uid"] and d["pilot"]==ld["pilot"]
            if pilot!=d["pilot"]:
                continue
            expired()
            prompts=[dict(prompt=PROMPT+a["prompt"],answers=list(ABC)) for a in d["views"]]
            assert len(prompts)==2 and all(len(a["options"])==4 for a in d["views"])
            if e is None:
                e=Native(config,prompts)
                assert e.mapping==ref["map"]
            else:
                e.questions(prompts)
            assert all(t==ref["tokens"] for t in e.tokens)
            check=d["task"] not in checked
            cases=[run_image(e,r,ld["layout"],check) for r in rs]
            checked.add(d["task"])
            assert all(cases[0]["arms"][a]["pos"]==cases[1]["arms"][a]["pos"] for a in ARMS)
            out=dict(uid=d["uid"],cases=cases,text=e.text,prefix=e.prefix,
                     templates=[sha(t["text"].encode()) for t in e.opts])
            print(json.dumps(out,allow_nan=False,separators=(",",":")),file=f,flush=True)
            count+=1
            if count%4==1:
                print(part,count,round(time.monotonic()-start,2),flush=True)
    assert count==(16 if pilot else 76)
    save("summary.json",dict(inputs=parents(),model="LLaVA7",tokens=ref["tokens"],arms=ARMS,seed=SEED,
              side=336,env=ENV,freeze=config["freeze"],prompt=PROMPT,n=count,part=part,map=e.mapping,
              checked=sorted(checked),elapsed=time.monotonic()-start,peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__=="__main__":
    main()
