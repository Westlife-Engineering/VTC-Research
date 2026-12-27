"""OS03. No CLIP features, model outputs or localization labels are used by the reader."""
import json
import sys
import time
import torch

from common import OUT,expired,save
from engine import tensor_hash
from fruitqa.read import setup,templates
from handbook.read import process,LETTERS
from handbook.panel import entries
from multitask.panel import rgb
from scorecard import parents
from semanticbudget.joint import pool
from semantictransfer.design import ARMS,KEYS,LIMIT,anchors,panel,prompts


@torch.inference_mode()
def main():
    phase,part = sys.argv[1:]
    ids = parents()
    jobs = panel(ids,phase,part)
    e,rd = setup("7B",ids,LETTERS,index=2)
    book = entries()
    meta = {}
    start = time.monotonic()
    with (OUT/"out.jsonl").open("x") as f:
        for i,(u,levels) in enumerate(jobs):
            expired()
            c = u["category"]
            im,p = process(e,rgb(u),672)
            assert p["grid"].tolist()==[[1,48,48]]
            words = prompts(c,book)
            ts = templates(e,p,im,list(words.values()),True,LETTERS,c not in meta)
            info = dict(words=words,template=[t["template"] for t in ts],tokens=[t["text"] for t in ts])
            assert info==meta.setdefault(c,info)
            assert info["tokens"][::2]==info["tokens"][1::2]
            row = dict(ticket=u["ticket"],digest=u["sha256"],category=c,repair=p["repair"],
                       pixels=tensor_hash(p["pixels"]),arms={})
            verify = not p["repair"] and not rd.checks
            for a in ARMS:
                v = pool(p["visual"],levels[a])
                ix = torch.tensor(anchors(levels[a]),device=e.device)
                assert len(ix)==(576 if a=="full" else 144)
                z = rd.run(p,ts,v,ix,a,(0,5) if verify else (),cap=LIMIT)
                row["arms"][a] = dict(coords=ix.tolist(),content=tensor_hash(v),
                                      answers=dict(zip(KEYS,z,strict=True)))
            print(json.dumps(row,separators=(",",":"),allow_nan=False),file=f,flush=True)
            if i%4==3:
                print(i+1,len(jobs),rd.calls,round(time.monotonic()-start,2))
    assert len(rd.checks)==2*len(ARMS) and rd.calls==len(jobs)*len(ARMS)
    save("summary.json",dict(inputs=ids,model="7B",phase=phase,part=part,n=len(jobs),meta=meta,keys=KEYS,
         checks=rd.checks,calls=rd.calls,tokens=rd.ids,cap=LIMIT,arms=ARMS,grid=p["grid"].tolist(),
         device_map=e.model.hf_device_map,peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__=="__main__":
    main()
