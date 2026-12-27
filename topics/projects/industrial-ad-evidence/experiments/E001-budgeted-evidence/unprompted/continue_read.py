"""OJ02. Fixed wording or records from a different photograph before an open location suffix."""
import json
import sys
import time

import torch

from amend.panel import SETS,select
from attentionqa.mass import representation
from batchcode.recheck import make
from common import OUT,expired,save,parent_file,read_jsonl,sha
from fruitqa.read import setup
from multitask.read import prepare
from scorecard import parents,read
from unprompted.blind import collect
from unprompted.lock import LIMIT
from unprompted.rubric import questions

BRANCHES = ("full","mean","blind")
DONORS = ("own","opposite","other_kind","both")
ARMS = ("alone","joint","stem_alone","stem_joint","neutral","uncertain",*DONORS)
STEM = "The defect is located"
OPEN = " It is located"


def plans(c,notes):
    q = questions(c)
    out = {"alone":(q["where"],""),"joint":(q["KW"],""),"stem_alone":(q["where"],STEM),
           "stem_joint":(q["KW"],STEM),"neutral":(q["KW"],"There is a visible defect."+OPEN),
           "uncertain":(q["KW"],"The exact defect type is unclear."+OPEN)}
    for name,text in zip(DONORS,notes,strict=True):
        text = text.strip()
        assert text and "<|" not in text
        if text[-1] not in ".!?":
            text += "."
        out[name] = q["KW"],text+OPEN
    assert tuple(out)==ARMS
    return out


def donors(rows,panel):
    # Gold is used only to build a full factorial of four unmodified messages.
    # All records are presented to all four items of a product, including the two conflicting diagonals.
    by = {u["ticket"]:u for u in select(read(panel)["inputs"][0]) if u["order"]==0}
    notes = {}
    for r,out in rows:
        u = by[r["ticket"]]
        z = out["mean"]["kind"]
        assert z["stop"]=="eos"
        label = (u["category"],2*u["defect"]+u["where"])
        assert label not in notes
        notes[label] = (r["ticket"],z["raw"])
    assert len(notes)==len(by)==24
    all_ = []
    for r,out in rows:
        u = by[r["ticket"]]
        c = r["category"]
        code = 2*u["defect"]+u["where"]
        g = [notes[c,code^j] for j in range(4)]
        assert g[0][0]==r["ticket"]
        all_.append(g)
    return all_


def extend(e,p,question,initial,visual):
    t = make(e,p,question,visual)
    if not initial:
        return t,0
    extra = e.tokenizer.encode(initial,add_special_tokens=False)
    assert e.tokenizer.decode(extra)==initial and not set(extra)&set(e.tokenizer.all_special_ids)
    prefix = ([dict(type="image",image=None)] if visual else [])+[dict(type="text",text=question)]
    raw = e.processor.apply_chat_template([dict(role="user",content=prefix)],tokenize=False,add_generation_prompt=True)
    assert e.tokenizer.encode(raw+initial,add_special_tokens=False)==e.tokenizer.encode(raw,add_special_tokens=False)+extra
    ext = torch.tensor([extra],device=e.device)
    ids = torch.cat((t["ids"],ext),1)
    mask = torch.ones_like(ids)
    pos = e.model.get_rope_index(ids,image_grid_thw=p["grid"] if visual else None,attention_mask=mask)[0]
    assert torch.equal(pos[:,:,:-len(extra)],t["pos"])
    assert torch.equal(pos[:,:,-len(extra):],t["pos"][:,:,-1:]+torch.arange(1,len(extra)+1,device=e.device))
    k = "after" if visual else "bare"
    t[k] = torch.cat([t[k],e.model.get_input_embeddings()(ext)],1)
    t.update(ids=ids,pos=pos,mask=mask,text=t["text"]+len(extra),template=sha((raw+initial).encode()))
    return t,len(extra)


@torch.inference_mode()
def main():
    m,part = sys.argv[1:]
    ids = parents()
    h,rows = collect([ids[0],ids[2]])
    assert m==h["model"]=="7B" and read(ids[0])["inputs"][0]==ids[3]
    sources = donors(rows,ids[3])
    e,rd = setup(m,ids,("A","B"))
    begin = time.monotonic()
    total = 0
    with (OUT/"continue.jsonl").open("x") as f:
        for j in range(int(part),len(rows),2):
            expired()
            r,_ = rows[j]
            c = r["category"]
            im,p,n,z = prepare(e,r)
            prompts = plans(c,[t for ticket,t in sources[j]])
            trace = dict(ticket=r["ticket"],digest=r["sha256"],donors=[k for k,t in sources[j]],arms={})
            for arm in BRANCHES:
                v,ix = representation(p["visual"],"mean" if arm=="mean" else "full")
                if arm=="blind":
                    v,ix = v[:0],ix[:0]
                items = [extend(e,p,*args,arm!="blind") for args in prompts.values()]
                ts = [b for b,l in items]
                tag = "recovered" if p["repair"] and arm=="full" else arm
                output = {}
                for start in (0,5):
                    check = (0,4) if arm!="blind" and not total else ()
                    ans = rd.run(p,ts[start:start+5],v,ix,tag,check,LIMIT)
                    for i,u in enumerate(ans,start):
                        output[ARMS[i]] = dict(template=ts[i]["template"],prefix=items[i][1],
                                     tokens=u["tokens"],raw=u["raw"],stop=u["stop"])
                trace["arms"][arm] = output
            print(json.dumps(trace,ensure_ascii=False,separators=(",",":")),file=f,flush=True)
            total += 1
            print(total,len(rows)//2,rd.calls,round(time.monotonic()-begin,2))
    assert total==12 and rd.calls==72
    save("summary.json",dict(inputs=ids,n=total,model=m,part=part,conditions=ARMS,arms=BRANCHES,
           cap=LIMIT,checks=rd.checks,peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
