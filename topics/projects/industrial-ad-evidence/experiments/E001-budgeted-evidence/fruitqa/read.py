"""NO01. Independent greeds, no question order feedback, counts never supplied to the reader."""
import json,sys,time

import torch

from attentionqa.mass import representation
from batchcode.recheck import make
from common import OUT,expired,save
from contrast.language import Sharded
from engine import Engine,tensor_hash
from fruitqa.design import ARMS,KEYS,WORDS,images,qa
from locofields.data import load_rgb
from multitask.precision import recover
from multitask.vqa import Answer
from scorecard import parents,read

LIMIT = 10


def setup(model,ids,words,index=1):
    assert model in ("3B","7B")
    e = Engine() if model=="3B" else Sharded(read(ids[index])["source"])
    rd = Answer(e)
    seq = [e.tokenizer.encode(x,add_special_tokens=False) for x in words]
    assert all(len(t)==1 for t in seq) and len(set(t[0] for t in seq))==len(words)
    rd.ids = [t[0] for t in seq]
    rd.letter = torch.tensor(rd.ids,device=rd.head)
    return e,rd


def templates(e,p,im,questions,visual,words,verify):
    result = []
    for q in questions:
        u = make(e,p,q,visual)
        if verify:
            prefix = ([dict(type="image",image=im)] if visual else [])
            seq = [dict(role="user",content=prefix+[dict(type="text",text=q)])]
            text = e.processor.apply_chat_template(seq,tokenize=False,add_generation_prompt=True)
            raw = e.tokenizer.encode(text,add_special_tokens=False)
            assert all(raw+e.tokenizer.encode(w,add_special_tokens=False)==
                       e.tokenizer.encode(text+w,add_special_tokens=False) for w in words)
            if visual:
                direct = e.inputs(im,p["side"],q)
                assert torch.equal(direct["ids"],u["ids"]) and torch.equal(direct["pixels"],p["pixels"])
            else:
                assert raw==u["ids"][0].tolist()
        result.append(u)
    return result


def infer(rd,p,ts,v,ix,arm,verify):
    # Qwen native comparison is also checked for the lower-resolution input.
    is_full = len(ix)==p["n"] and arm in ("full","small") and not p.get("repair")
    label = "full" if is_full else arm
    check = (0,len(ts)//2,len(ts)-1) if verify and len(ix) else ()
    answers = rd.run(p,ts,v,ix,label,check,cap=LIMIT)
    return dict(answers=answers,content=tensor_hash(v),selected=ix.tolist(),
                templates=[t["template"] for t in ts],text=[t["text"] for t in ts])


def photograph(e,rd,r,verify):
    qs = list(qa().values())
    im = load_rgb(r)
    out,meta = {},{}
    for side,methods in ((392,ARMS[:-1]),(196,("small",))):
        p = e.prepare(im,side,taps=(16,),prompt=qs[0])
        p["repair"] = recover(e,p)
        meta[side] = dict(repair=p["repair"],native=tensor_hash(p["visual"]),pixels=tensor_hash(p["pixels"]))
        ts = templates(e,p,im,qs,True,WORDS,verify)
        assert torch.equal(ts[0]["ids"],p["ids"]) and torch.equal(ts[0]["pos"],p["pos"])
        for method in methods:
            v,ix = ((p["visual"],torch.arange(p["n"],device=e.device)) if method=="small"
                    else representation(p["visual"],method))
            out[method] = infer(rd,p,ts,v,ix,method,verify)
        if verify and side==392:
            text = templates(e,p,None,qs,False,WORDS,True)
            control = infer(rd,p,text,v[:0],ix[:0],"blind",False)
            for j in (0,len(text)-1):
                ids = text[j]["ids"]
                native = e.model.generate(input_ids=ids,attention_mask=text[j]["mask"],do_sample=False,
                                          repetition_penalty=1.,max_new_tokens=LIMIT,use_cache=True)
                assert control["answers"][j]["tokens"]==native[0,len(ids[0]):].tolist()
            save("blind.json",control)
    return dict(ticket=r["ticket"],sha256=r["sha256"],meta=meta,arms=out)


@torch.inference_mode()
def main():
    model, = sys.argv[1:]
    ids = parents()
    rows = images(ids[0])
    e,rd = setup(model,ids,WORDS)
    begin = time.monotonic()
    with (OUT/"read.jsonl").open("x") as f:
        for i,r in enumerate(rows):
            expired()
            o = photograph(e,rd,r,i==0)
            print(json.dumps(o,separators=(",",":"),allow_nan=False),file=f,flush=True)
            print(i+1,len(rows),rd.calls,round(time.monotonic()-begin,1))
    save("summary.json",dict(inputs=ids,panel=ids[0],model=model,n=len(rows),calls=rd.calls,tokens=rd.ids,
                 prompts=qa(),keys=KEYS,words=WORDS,methods=ARMS,cap=LIMIT,checks=rd.checks,
                 peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
