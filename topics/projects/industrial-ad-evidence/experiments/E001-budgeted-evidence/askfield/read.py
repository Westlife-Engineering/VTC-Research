"""RG01. One native two-way request, repeated with independent nuisance orders."""
import json
import sys
import time

import torch
from PIL import Image

from askfield.design import ARMS, CAP, KEYS, prompts
from attentionqa.mass import representation
from common import OUT, expired, save
from engine import tensor_hash
from fruitqa.read import setup, templates
from multitask.panel import rgb
from multitask.precision import recover
from scorecard import parents, read


@torch.inference_mode()
def main():
    model, = sys.argv[1:]
    ids = parents()
    items = read(ids[0], model+".json")
    e, rd = setup(model, ids, "AB")
    begin = time.monotonic()
    seen = set()
    cache = {}
    with (OUT/"asks.jsonl").open("x") as f:
        for i, item in enumerate(items):
            expired()
            q = item["query"]
            c = q["category"]
            im = rgb(q).resize((392,392), Image.Resampling.BICUBIC)
            p = e.prepare(im, 392, taps=(16,))
            p["repair"] = recover(e,p)
            out = dict(ticket=q["ticket"], image=q["sha256"], repair=p["repair"], arms={})
            for arm in ARMS:
                record = item["arms"][arm]
                v, ix = representation(p["visual"], arm)
                assert tensor_hash(v) == record["content"] and ix.tolist() == record["ids"]
                name = "recovered" if arm=="full" and p["repair"] else arm
                pairs = prompts(c, record)
                answer, blind, keys = [], [], []
                for j in (0, 4):
                    batch = pairs[j:j+4]
                    check = c not in seen and not j
                    ts = templates(e,p,im,batch,True,"AB",check)
                    keys.extend(t["template"] for t in ts)
                    answer.extend(rd.run(p,ts,v,ix,name,(0,3) if check else (),CAP))
                    if tuple(batch) not in cache:
                        ts = templates(e,p,None,batch,False,"AB",check)
                        cache[tuple(batch)] = rd.run(p,ts,v[:0],ix[:0],"blind",(),CAP)
                    blind.extend(cache[tuple(batch)])
                out["arms"][arm] = dict(answer=answer, blind=blind, keys=keys,
                                        content=record["content"], prompts=pairs)
            seen.add(c)
            print(json.dumps(out,allow_nan=False,separators=(",",":")),file=f,flush=True)
            print(i+1,len(items),rd.calls,round(time.monotonic()-begin,2))
    assert rd.calls == len(items)*4+len(cache)
    save("summary.json",dict(inputs=ids,model=model,n=len(items),keys=KEYS,cap=CAP,
        calls=rd.calls,blind_batches=len(cache),tokens=rd.ids,checks=rd.checks,
        peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__ == "__main__":
    main()
