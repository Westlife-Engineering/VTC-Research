"""MY03. Lift ND01b shared physical regions to twice the linear resolution."""
import json
import time

import torch

from common import OUT,expired,parent_file,read_jsonl,save
from contrast.language import Sharded
from engine import tensor_hash
from identical.freeze import restore
from multitask.panel import rgb
from multitask.regions import cells
from multitask.vqa import Answer
from reallocateqa.measure import pooling
from scalespaceqa.grid import position
from scalespaceqa.read import Count,encode
from scalespaceqa.ratio import ratio,A
from scorecard import parents,read

LAYOUTS=("hot","cold")
READS=("detail","repeat")
ARMS=tuple(f"{x}.{a}.raw" for x in LAYOUTS for a in READS)
ENDPOINTS=("full","full784",A)


def lift(z,layout):
    assert layout in LAYOUTS
    def children(k):
        i=56*(k//14)+2*(k%14)
        return [i,i+1,i+28,i+29]
    def descendants(k):
        return sorted(i for j in cells([k]) for i in children(j))
    merged=[k for old in z["coarse"] for k in old]
    assert len(set(merged))==16 and not set(merged)&set(z[layout])
    small=set(cells(z[layout]))
    other=set(range(196))-small-set(cells(merged))
    assert len(other)==116 and len(small)==16
    out=[(descendants(k),descendants(k)) for k in merged]
    out.extend((children(k),children(k)) for k in other)
    out.extend(([i],children(k)) for k in small for i in children(k))
    out.sort(key=lambda pair:pair[0][0])
    assert len(out)==196 and sorted(i for a,b in out for i in a)==list(range(784))
    # Collapse selected native 28x28 supports back to old 7x7 regions.
    for size,old in ((1,z[layout]),(16,merged)):
        assert sorted(i for g,_ in out if len(g)==size for i in g)==sorted(i for k in old for i in descendants(k))
    return out


def cases(panel,nd):
    summary=read(nd)
    assert summary["model"]=="7B" and summary["n"]==92
    plans={x["uid"]:x["design"] for r in summary["inputs"][2:] for x in read_jsonl(parent_file(r,"density.jsonl"))}
    jobs=[(d,rs,plans[d["uid"]]) for d,rs in restore(panel,"all")
          if all(r["status"]=="abnormal" for r in rs)]
    assert len(jobs)==len(plans)==92 and sum(d["pilot"] for d,_,_ in jobs)==16
    return sorted(jobs,key=lambda x:not x[0]["pilot"])


def one(e,rd,ctr,r,views,z,check):
    im=rgb(r)
    start=len(ctr.events)
    p,ts,_,_,h=encode(e,im,views,784,check)
    v=p["visual"]
    u,ix=ratio(v)
    assert h["repair"] is None
    out=dict(image=r["sha256"],meta=h,mean=tensor_hash(u),events=ctr.events[start:],arms={})
    def run(a,q,txt,w,sel,area=None):
        start=len(ctr.events)
        native=a in ("full","full784")
        raw=rd.run(q,txt,w,sel,"full" if native else a,(0,1) if check else ())
        out["arms"][a]=dict(answers=raw,selected=sel.tolist(),content=tensor_hash(w),
            coords=[tensor_hash(position(t,sel,784 if q is p else 392)) for t in txt],
            area=area.tolist() if area is not None else None,events=ctr.events[start:])
    for place in LAYOUTS:
        data,anchors,area=pooling(v,lift(z,place))
        assert torch.equal(data[1][area==1],u[(anchors[area==1]//56)*14+anchors[area==1]%28//2])
        for typ,w in zip(READS,data,strict=True):
            run(f"{place}.{typ}.raw",p,ts,w,anchors,area)
    if check:
        start=len(ctr.events)
        lo,lt,_,_,_=encode(e,im,views,392,check)
        out["events"].extend(ctr.events[start:])
        run("full",lo,lt,lo["visual"],torch.arange(196,device=e.device))
        run("full784",p,ts,v,torch.arange(784,device=e.device))
        run(A,p,ts,u,ix)
    return out


@torch.inference_mode()
def main():
    ids=parents()
    jobs=cases(ids[1],ids[2])
    e=Sharded(read(ids[0])["source"])
    rd=Answer(e)
    assert rd.ids==read(ids[3])["tokens"]==read(ids[4])["tokens"]
    ctr=Count(e)
    start=time.monotonic()
    with (OUT/"density.jsonl").open("x") as f:
        for i,(d,rs,z) in enumerate(jobs):
            expired()
            x=[one(e,rd,ctr,r,d["views"],z,i in (0,16)) for r in rs]
            print(json.dumps(dict(uid=d["uid"],design=z,cases=x),allow_nan=False,separators=(",",":")),
                  file=f,flush=True)
            print(i+1,len(jobs),rd.calls,round(time.monotonic()-start,2),flush=True)
    ctr.close()
    save("summary.json",dict(inputs=ids,n=len(jobs),model="7B",panel=ids[1],tokens=rd.ids,
        checks=rd.checks,cap=8,calls=rd.calls,arms=ARMS,counts=dict(ctr.values),peak=[
            torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__=="__main__":
    main()
