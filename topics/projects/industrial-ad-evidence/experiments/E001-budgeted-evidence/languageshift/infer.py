"""RK01. Generate independent order-balanced answers and keep first-step logits."""
import json
import sys
from collections import Counter

import torch
from attentionqa.mass import representation
from common import OUT, expired, save
from engine import tensor_hash
from fruitqa.read import setup, templates
from handbook.read import LETTERS, process
from languageshift.design import KEYS, LIMIT, retrieve
from multitask.panel import rgb
from scorecard import parents


def run(rd, p, ts, v, ix, arm, verify):
    out = {}
    for start in (0,8):
        # Batch together all languages and orders for a single stem variant.
        answers = rd.run(p,ts[start:start+8],v,ix,arm,(0,3,4,7) if verify else (),LIMIT)
        out.update(zip(KEYS[start:start+8],answers,strict=True))
    return out


@torch.inference_mode()
def main():
    model, phase = sys.argv[1:]
    ids = parents()
    q,_,words = retrieve(ids[0])
    assert phase in ("pilot","rest","all")
    jobs = [x for x in q if phase in (x["split"],"all")]
    e,rd = setup(model,ids,LETTERS)
    meta,blind = {},{}
    with (OUT/"answers.jsonl").open("x") as f:
        for i,x in enumerate(jobs):
            expired()
            c = x["category"]
            im,p = process(e,rgb(x),392)
            assert p["grid"].tolist()==[[1,28,28]]
            qs = [words[c][k] for k in KEYS]
            ts = templates(e,p,im,qs,True,LETTERS,i==0)
            layout = {k:[t["text"],t["template"]] for k,t in zip(KEYS,ts,strict=True)}
            assert layout==meta.setdefault(c,layout)
            for a,b in zip(ts[::2],ts[1::2],strict=True):
                assert Counter(a["ids"][0].tolist())==Counter(b["ids"][0].tolist())
            if c not in blind:
                bs = templates(e,p,im,qs,False,LETTERS,i==0)
                empty = torch.arange(0,device=e.device)
                blind[c] = run(rd,p,bs,p["visual"][:0],empty,"blind",False)
                if not i:
                    for j in (0,7):
                        tok = e.model.generate(input_ids=bs[j]["ids"],attention_mask=bs[j]["mask"],
                            do_sample=False,repetition_penalty=1.,max_new_tokens=LIMIT,use_cache=True)
                        assert blind[c][KEYS[j]]["tokens"]==tok[0,bs[j]["text"]:].tolist()
            row = dict(ticket=x["ticket"],digest=x["sha256"],category=c,repair=p["repair"],arms={})
            check = not p["repair"] and not rd.checks
            for arm in ("full","mean"):
                v,ix = representation(p["visual"],arm)
                answers = run(rd,p,ts,v,ix,arm,check)
                row["arms"][arm] = dict(coords=ix.tolist(),content=tensor_hash(v),answers=answers)
            print(json.dumps(row,separators=(",",":"),allow_nan=False),file=f,flush=True)
            if i%8==7:
                print(i+1,len(jobs),rd.calls)
    assert len(rd.checks)==16 and rd.calls==4*len(jobs)+16
    save("blind.json",blind)
    save("summary.json",dict(inputs=ids,model=model,phase=phase,n=len(jobs),layout=meta,keys=KEYS,
        checks=rd.checks,calls=rd.calls,tokens=rd.ids,cap=LIMIT,
        peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
