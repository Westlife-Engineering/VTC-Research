"""NL01. One free-form point, one frozen visual representation at a time."""
import json
import time
import torch

from common import OUT,expired,save,sha
from contrast.language import Sharded
from engine import tensor_hash
from multitask.panel import panel
from multitask.read import prepare
from multitask.vqa import Answer
from reallocateqa.multiread import locations,variants
from scorecard import parents,read

PROMPT=("This 392 by 392 pixel image shows a defective product. "
        "Point to one pixel inside a visible defect. If there are several defects, choose just one. "
        "Use integer pixel coordinates with the origin at the top left, x increasing to the right "
        "and y increasing downwards. Both x and y must be between 0 and 391 inclusive. "
        "Return only a JSON array [x, y] with the two integers.")
ARMS=("full","mean","own.detail","mirror.detail")
CAP=32


def jobs(rid):
    items=[r for r in panel(rid,"pilot") if r["status"]=="abnormal"]
    assert len(items)==16
    return items


def point_template(e,p,im,prompt=PROMPT):
    t=e.inputs(im,392,prompt)
    assert t["n"]==196 and torch.equal(t["grid"],p["grid"]) and torch.equal(t["pixels"],p["pixels"])
    pos=e.model.get_rope_index(t["ids"],t["grid"],attention_mask=t["mask"])[0]
    emb=e.model.get_input_embeddings()(t["ids"])
    j=t["prefix"]
    t.update(before=emb[:,:j].clone(),after=emb[:,j+196:].clone(),pos=pos,template=sha(t["prompt_text"].encode()))
    return t


@torch.inference_mode()
def main(prompt=PROMPT,cap=CAP,filename="points.jsonl",sources=None):
    ids=parents()
    if sources is None:
        items=jobs(ids[0])
    else:
        assert sources in ("01","23")
        items=[r for r in panel(ids[0],"rest",sources) if r["status"]=="abnormal"]
        assert len(items)==40
    h=read(ids[2])
    assert h["model"]=="7B" and h["panel"]==ids[0] and h["part"]==("pilot" if sources is None else "rest")
    e=Sharded(read(ids[1])["source"])
    rd=Answer(e)
    begin=time.monotonic()
    with (OUT/filename).open("x") as f:
        for i,r in enumerate(items):
            expired()
            im,p,n,dist=prepare(e,r)
            layout=locations(dist.tolist())
            t=point_template(e,p,im,prompt)
            raw=dict(image=r["sha256"],id=r["id"],reference=r["reference_sha256"],visual=tensor_hash(p["visual"]),
                     refvis=tensor_hash(n["visual"]),repair=p["repair"],normal_repair=n["repair"],design=layout,
                     template=t["template"],values=dist.tolist(),text=t["text"],arms={})
            opts={k:(v,ix) for k,v,ix in variants(p["visual"],n["visual"],layout) if k in ARMS}
            opts["full"]=(p["visual"],torch.arange(196,device=e.device))
            for arm in ARMS:
                v,ix=opts[arm]
                assert len(ix)==(196 if arm=="full" else 49)
                check=(0,) if not i and not p["repair"] else ()
                a,=rd.run(p,[t],v,ix,arm,check,cap=cap)
                raw["arms"][arm]=dict(selected=ix.tolist(),content=tensor_hash(v),answer=a)
            print(json.dumps(raw,allow_nan=False,separators=(",",":")),file=f,flush=True)
            print(i+1,len(items),rd.calls,round(time.monotonic()-begin,1),flush=True)
    save("summary.json",dict(inputs=ids,model="7B",panel=ids[0],sources=sources,n=len(items),prompt=prompt,cap=cap,
                             arms=ARMS,calls=rd.calls,checks=rd.checks,side=392,
                             peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__=="__main__":
    main()
