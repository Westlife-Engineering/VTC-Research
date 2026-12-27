"""NL03. Intervene on coordinate axes and duplicate order without restoring detail."""
import json
import sys
import time
import torch

from common import OUT,expired,save
from contrast.language import Sharded
from engine import tensor_hash
from multitask.panel import panel
from multitask.read import prepare
from multitask.vqa import Answer
from pointqa.box_read import PROMPT,CAP
from pointqa.read import point_template
from reallocateqa.multiread import locations,variants
from reallocateqa.plan import pieces
from scorecard import parents,read

BASE=("full","mean","own.detail")
ARMS=("mean.BL","mean.TR","mean.BR","own.BL","dup.group","dup.raster","dup.native")


def options(v,n,design):
    u={k:(x,i) for k,x,i in variants(v,n,design) if k in BASE}
    ids=torch.arange(196,device=v.device)
    u["full"]=(v,ids)
    m,ix=u["mean"]
    own,iown=u["own.detail"]
    assert torch.equal(ix,ids.view(14,14)[::2,::2].flatten())
    for arm,offset in zip(ARMS[:3],(14,1,15),strict=True):
        u[arm]=(m,ix+offset)
    spans=pieces(design["own"],"hot")
    assert iown.tolist()==[a[0] for a,b in spans]
    bottom=torch.tensor([max(a)//14*14+a[0]%14 for a,b in spans],device=v.device)
    assert all(j in a for j,(a,b) in zip(bottom.tolist(),spans,strict=True))
    u["own.BL"]=(own,bottom)
    tile=(ids//28)*7+(ids%14)//2
    order=tile.argsort(stable=True)
    assert torch.equal(tile[order],torch.arange(49,device=v.device).repeat_interleave(4))
    raster=m[tile]
    anchors=ix[tile]
    u["dup.group"]=(raster[order],anchors[order])
    u["dup.raster"]=(raster,anchors)
    u["dup.native"]=(raster,ids)
    return u


@torch.inference_mode()
def main():
    group,=sys.argv[1:]
    ids=parents()
    h=read(ids[2])
    assert group in ("01","23") and h["sources"]==group and h["panel"]==ids[0]
    assert h["model"]=="7B" and h["prompt"]==PROMPT and h["cap"]==CAP
    jobs=[r for r in panel(ids[0],"rest",group) if r["status"]=="abnormal"]
    assert len(jobs)==40
    e=Sharded(read(ids[1])["source"])
    rd=Answer(e)
    start=time.monotonic()
    with (OUT/"boxes.jsonl").open("x") as f:
        for i,r in enumerate(jobs):
            expired()
            im,p,n,values=prepare(e,r)
            t=point_template(e,p,im,PROMPT)
            design=locations(values.tolist())
            arms=options(p["visual"],n["visual"],design)
            sample=dict(id=r["id"],image=r["sha256"],reference=r["reference_sha256"],
                        visual=tensor_hash(p["visual"]),refvis=tensor_hash(n["visual"]),
                        values=values.tolist(),repair=p["repair"],normal_repair=n["repair"],
                        template=t["template"],text=t["text"],design=design,arms={})
            check=i in (0,20)
            for arm in (*BASE,*ARMS):
                x,ix=arms[arm]
                record=dict(content=tensor_hash(x),selected=ix.tolist())
                if check or arm in ARMS:
                    test=(0,) if check and p["repair"] is None else ()
                    answer,=rd.run(p,[t],x,ix,arm,test,cap=CAP)
                    record["answer"]=answer
                sample["arms"][arm]=record
            print(json.dumps(sample,allow_nan=False,separators=(",",":")),file=f,flush=True)
            print(i+1,len(jobs),rd.calls,round(time.monotonic()-start,1),flush=True)
    save("summary.json",dict(inputs=ids,model="7B",panel=ids[0],sources=group,n=len(jobs),prompt=PROMPT,
         cap=CAP,arms=ARMS,base=BASE,calls=rd.calls,checks=rd.checks,side=392,
         peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__=="__main__":
    main()
