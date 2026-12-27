"""NO03. Ask the original six binary questions of any possible pair of single digits."""
from itertools import product
import json,sys,time

import torch

from batchcode.recheck import make
from common import OUT,expired,save
from fruitqa.design import DECISIONS,WORDS,qa
from fruitqa.read import LIMIT,setup
from scorecard import parents,read

DIGITS = tuple(product(range(10),repeat=2))
VALUES = DIGITS+(None,)


def header(pair):
    if pair is None:
        return "Inventory: counts unavailable.\n"
    a,b = pair
    return f"Inventory: {a} whole nectarines, {b} whole tangerines.\n"


@torch.inference_mode()
def main():
    model, = sys.argv[1:]
    ids = parents()
    source = read(ids[0])
    assert source["model"]==model and source["prompts"]==qa()
    e,rd = setup(model,ids,WORDS)
    assert source["tokens"]==rd.ids
    empty = torch.empty((0,e.width),device=e.device,dtype=torch.half)
    ix = torch.arange(0,device=e.device)
    qs = [qa()[k] for k in DECISIONS]
    start = time.monotonic()
    checks = []
    with (OUT/"catalog.jsonl").open("x") as f:
        for i,pair in enumerate(VALUES):
            expired()
            ts = [make(e,None,header(pair)+q,False) for q in qs]
            outputs = rd.run(None,ts,empty,ix,"text",cap=LIMIT)
            if i in (0,33,100):
                for j in (0,5):
                    t = ts[j]
                    raw = e.model.generate(input_ids=t["ids"],attention_mask=t["mask"],do_sample=False,
                                           max_new_tokens=LIMIT,repetition_penalty=1.,use_cache=True)
                    ok = raw[0,t["ids"].shape[1]:].tolist()==outputs[j]["tokens"]
                    checks.append(dict(code=i,question=j,ok=ok))
                    assert ok
            row = dict(fields=pair,header=header(pair),templates=[t["template"] for t in ts],
                       text=[t["text"] for t in ts],answers=outputs)
            print(json.dumps(row,separators=(",",":"),allow_nan=False),file=f,flush=True)
            if i%20==0:
                print(i+1,rd.calls,round(time.monotonic()-start,1))
    save("summary.json",dict(inputs=ids,model=model,tokens=rd.ids,n=len(VALUES),calls=rd.calls,
                             keys=DECISIONS,cap=LIMIT,checks=checks,
                             peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
