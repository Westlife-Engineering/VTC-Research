"""NI02. Only update the visible position ids. Compare both endpoints with NI01."""
import json
import sys
import time
from crossmass.replay import ABC,ENV,Native,PROMPT,digest,output
from PIL import Image
import torch

from common import OUT,parent_file,read_jsonl,save,sha,expired
from crossdensity.layout import jobs
from crossdensity.positions import ARMS,TASKS,pilot,positions
from multitask.panel import rgb
from scorecard import parents,read


def image(e,r,base):
    im=rgb(r).resize((392,392),Image.Resampling.BICUBIC)
    pix,v=e.visual(im)
    assert sha(im.tobytes())==base["rgb"] and digest(pix)==base["pixels"]
    mean=v.float().reshape(12,2,12,2,-1).mean((1,3)).reshape(144,-1).half()
    anchors=torch.arange(576,device=e.dev).view(24,24)[::2,::2].reshape(-1)
    key=digest(mean)
    assert key==base["arms"]["mean"]["content"]
    x,orig,pad=e.feed(mean,anchors,False)
    initial=digest(x)
    arms={}
    for name in ARMS:
        pos=orig.clone()
        for i,t in enumerate(e.text):
            pos[i,:t+144]=torch.as_tensor(positions(name,e.prefix,t),device=e.dev)
        if name in ("mean","tight_mean"):
            assert digest(pos)==base["arms"][name]["pos"]
        assert torch.equal(x[0,e.prefix:e.prefix+144],mean)
        z=output(e,x,pos,pad)
        assert torch.isfinite(z).all()
        result=dict(scores=z.gather(1,e.tokix).tolist(),top=z.argmax(-1).tolist(),pos=digest(pos),
                    mass=z.softmax(-1).gather(1,e.tokix[:,:4]).sum(-1).tolist())
        if name in ("mean","tight_mean"):
            assert all(base["arms"][name][k]==result[k] for k in result)
        arms[name]=result
    assert digest(x)==initial and len({v["pos"] for v in arms.values()})==len(ARMS)
    return dict(image=r["sha256"],content=key,embed=initial,arms=arms)


@torch.inference_mode()
def main():
    frozen,assets,mv,_,raw1,raw2,_=parents()[:7]
    part=sys.argv[1]
    assert part in ("pilot","rest")
    ref=read(mv)
    earlier={t["uid"]:t for j in (raw1,raw2) for t in read_jsonl(parent_file(j,"density.jsonl"))}
    assert len(earlier)==92
    e=None
    count=0
    start=time.monotonic()
    with (OUT/"shift.jsonl").open("x") as f:
        for d,rs in jobs(frozen):
            if d["task"] not in TASKS or pilot(d)!=(part=="pilot"):
                continue
            expired()
            base=earlier[d["uid"]]
            prompts=[dict(prompt=PROMPT+a["prompt"],answers=list(ABC)) for a in d["views"]]
            if e is None:
                e=Native(read(assets),prompts)
            else:
                e.questions(prompts)
            assert e.prefix==base["prefix"] and e.text==base["text"]
            assert all(t==ref["tokens"] for t in e.tokens)
            assert [sha(t["text"].encode()) for t in e.opts]==base["templates"]
            cases=[image(e,r,b) for r,b in zip(rs,base["cases"],strict=True)]
            assert all(cases[0]["arms"][k]["pos"]==cases[1]["arms"][k]["pos"] for k in ARMS)
            out=dict(uid=d["uid"],cases=cases)
            print(json.dumps(out,allow_nan=False),file=f,flush=True)
            count+=1
            if count%5==1:
                print(part,count,round(time.monotonic()-start,2),flush=True)
    assert count==(20 if part=="pilot" else 60)
    save("summary.json",dict(inputs=parents(),model="LLaVA7",tokens=ref["tokens"],arms=ARMS,
          env=ENV,freeze=ref["freeze"],n=count,prompt=PROMPT,map=e.mapping,part=part,side=336))


if __name__=="__main__":
    main()
