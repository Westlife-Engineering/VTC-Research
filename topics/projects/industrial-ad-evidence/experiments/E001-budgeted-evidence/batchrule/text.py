"""OU01. Give unambiguous, perfectly transcribed occupancy to test the reasoning step before VTC."""
from collections import defaultdict
import json
import sys
import time

import torch

from batchcode.recheck import make
from batchrule.design import CAP,LETTERS
from batchrule.freeze import retrieve,textrows
from common import expired,save
from fruitqa.read import setup
from scorecard import parents


@torch.inference_mode()
def main():
    ids = parents()
    model, = sys.argv[1:]
    retrieve(ids[0])
    e,rd = setup(model,ids,LETTERS)
    unique = {r["uid"]:r["body"] for r in textrows()}
    assert len(unique)==168
    batches = defaultdict(list)
    for k,body in unique.items():
        t = make(e,None,body,False)
        batches[t["text"]].append((k,t))
    out,checks = {},[]
    start = time.monotonic()
    for n,g in sorted(batches.items()):
        for i in range(0,len(g),8):
            expired()
            keys,ts = zip(*g[i:i+8],strict=True)
            bare = ts[0]["bare"]
            zero = ts[0]["ids"].flatten()[:0]
            a = rd.run(None,ts,bare[0,:0],zero,"text",cap=CAP)
            if i==0:
                t = ts[0]
                native = e.model.generate(input_ids=t["ids"],attention_mask=t["mask"],do_sample=False,
                            repetition_penalty=1.,max_new_tokens=CAP,use_cache=True)
                ref = native[0,n:].tolist()
                gen, = rd.run(None,[t],bare[0,:0],zero,"text",cap=CAP)
                assert ref==gen["tokens"]
                checks.append(dict(length=n,uid=keys[0],match=ref==a[0]["tokens"],native=ref,
                              diff=max(abs(v-w) for v,w in zip(gen["scores"],a[0]["scores"]))))
            for k,t,z in zip(keys,ts,a,strict=True):
                assert k not in out
                out[k] = dict(length=n,template=t["template"],**z)
        print(n,len(g),len(out),round(time.monotonic()-start,2))
    assert len(out)==len(unique)
    save("answers.json",out)
    save("summary.json",dict(inputs=ids,model=model,n=len(out),checks=checks,keys=LETTERS,calls=rd.calls,
                cap=CAP,peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
