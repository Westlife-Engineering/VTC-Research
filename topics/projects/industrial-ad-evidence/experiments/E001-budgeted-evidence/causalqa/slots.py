"""MZ02. Expose exactly one additional key per alternative to the visual queries."""
import json
import sys
import time

from PIL import Image
import torch

from causalqa.priming import before,alter,BUDGETS
from common import OUT,expired,save
from contrast.language import Sharded
from engine import Engine,tensor_hash
from identical.freeze import restore
from identical.read import variants
from multitask.panel import rgb
from multitask.precision import recover
from multitask.vqa import ABC,Answer
from scorecard import parents,read

MODES = ("open","body","stem","label","dot","begin","end","newline","bridge","even","early")


def choose(tok,t,q):
    raw = t["ids"][0].tolist()
    at = start = t["cuts"]["stem"]
    end = t["cuts"]["body"]
    pre = t["prefix"]
    roles = []
    for a,v in zip(ABC,q["options"]):
        text = f"{a}. {v}\n"
        ids = tok.encode(text,add_special_tokens=False)
        assert raw[at:at+len(ids)]==ids
        words = [tok.decode([k],skip_special_tokens=False,clean_up_tokenization_spaces=False) for k in ids]
        assert words[:2]==[a,"."] and words[-1].endswith("\n")
        lex = [at+j for j,w in enumerate(words) if j>=2 and any(c.isalnum() for c in w)]
        assert lex
        roles.append(dict(label=at,dot=at+1,begin=lex[0],end=lex[-1],newline=at+len(ids)-1,
                          bare=words[-1]=="\n"))
        at+=len(ids)
    assert at==end
    n = len(roles)
    picks = {k:[r[k] for r in roles] for k in ("label","dot","begin","end","newline")}
    picks.update(bridge=list(range(pre-n,pre)),early=list(range(start,start+n)),
                 even=[start+(2*i+1)*(end-start)//(2*n) for i in range(n)])
    assert pre-end>=n
    assert all(len(set(v))==n and all(start<=i<pre for i in v) for v in picks.values())
    return dict(cut=start,stop=end,pre=pre,positions=picks,roles=roles,template=t["template"])


def measure(e,rd,r,views,check):
    im = rgb(r).resize((392,392),Image.Resampling.BICUBIC)
    p = e.prepare(im,392,taps=(16,))
    repair = recover(e,p)
    ts = [before(e,p,im,v,check) for v in views]
    slots = [choose(e.tokenizer,t,v) for t,v in zip(ts,views,strict=True)]
    out = dict(visual=tensor_hash(p["visual"]),image=r["sha256"],repair=repair,slots=slots,arms={})
    for name,v,ix in variants(p["visual"]):
        if name not in BUDGETS:
            continue
        expired()
        for mode in MODES:
            add = [u["positions"][mode] for u in slots] if mode in slots[0]["positions"] else None
            with alter(e,ts,len(ix),"stem" if add else mode,add) as states:
                answers = rd.run(p,ts,v,ix,name)
            h, = states
            a,b = h.float()
            out["arms"][name+"."+mode] = dict(selected=ix.tolist(),content=tensor_hash(v),answers=answers,
                    distance=float((a-b).norm()/a.norm()),states=[tensor_hash(g) for g in h])
    return out


@torch.inference_mode()
def main():
    model,part = sys.argv[1:]
    assert model in ("3B","7B")
    ids = parents()
    frozen = ids[1 if model=="3B" else 2]
    jobs = restore(frozen,part)
    e = Engine() if model=="3B" else Sharded(read(ids[1])["source"])
    rd = Answer(e)
    start = time.monotonic()
    with (OUT/"slots.jsonl").open("x") as f:
        for i,(d,rows) in enumerate(jobs):
            expired()
            cases = [measure(e,rd,r,d["views"],not i) for r in rows]
            assert cases[0]["slots"]==cases[1]["slots"]
            print(json.dumps(dict(uid=d["uid"],cases=cases),allow_nan=False,separators=(",",":")),file=f,flush=True)
            print(i+1,len(jobs),rd.calls,round(time.monotonic()-start,2))
    save("summary.json",dict(inputs=ids,model=model,frozen=frozen,n=len(jobs),part=part,tokens=rd.ids,cap=8,
                             modes=MODES,budgets=BUDGETS,calls=rd.calls,
                             peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
