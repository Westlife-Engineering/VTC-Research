"""OD01. Before a question arrives, which written positions can carry a view of the image?"""
import json
import sys
import time

import torch

from attentionqa.mass import representation
from batchcode.recheck import make
from common import OUT,expired,save,parent_file,read_jsonl
from dialogue.cache import contexts,cost,decode,template,unsplit,write
from dialogue.parts import patch
from engine import tensor_hash
from fruitqa.design import WORDS as FRUIT_WORDS,qa,images
from fruitqa.read import setup
from locofields.data import load_rgb
from multitask.precision import recover
from scorecard import parents,read
from slotqa.design import WORDS as BOTTLE_WORDS,questions,panel

BEGIN = ("You are examining a photograph for a later inspection. "
         "There are two separate instructions for what to look at before the next question. ")
END = " Think carefully about the relevant details in the photo before the next question arrives. Reply only OK."
PHRASES = {
    "fruit":("the exact numbers of whole nectarines and whole tangerines inside the breakfast box",
             "the colors and shapes of the cereal pieces and small toppings inside the breakfast box"),
    "bottle":("the exact number and types of stickers at the upper and lower sites on the bottle",
              "the color and level of the liquid inside the bottle and the appearance of the cap")
}
RECORD = "OK"
MODES = ("attend","ignore")
AREAS = ("before","target","other","after")
METHODS = ("blind","live","evict",*AREAS,"named","read_all")


def scenario(domain):
    if domain=="fruit":
        return qa(),FRUIT_WORDS
    assert domain=="bottle"
    return questions(),BOTTLE_WORDS


def prompts(tok,domain,reverse=False):
    def encode(t):
        return tok.encode(t,add_special_tokens=False)
    x,y = PHRASES[domain]
    if reverse:
        x,y = y,x
    for pos,neg in (("Check","Skip"),("Examine","Ignore"),("Study","Ignore"),("Check","Ignore")):
        result = {}
        for m,(a,b) in zip(MODES,((pos,neg),(neg,pos)),strict=True):
            if reverse:
                a,b = b,a
            p = BEGIN+a+" "+x+". "+b+" "+y+"."
            text = p+END
            ids = encode(text)
            loc = {}
            for tag,t in (("before",BEGIN.rstrip()),("target",BEGIN+a+" "+x),
                          ("other",p[:-1]),("after",p+END.split(" Reply")[0].removesuffix("."))):
                r = encode(t)
                assert ids[:len(r)]==r
                loc[tag] = list(range(len(r)-8,len(r)))
            assert len({i for g in loc.values() for i in g})==32
            if reverse:
                loc["target"],loc["other"] = loc["other"],loc["target"]
            result[m] = dict(text=text,ids=ids,loc=loc)
        a,b = result.values()
        if a["loc"]==b["loc"] and len(a["ids"])==len(b["ids"]):
            diff = [j for j,(u,v) in enumerate(zip(a["ids"],b["ids"],strict=True)) if u!=v]
            assert diff and not any(j in diff for group in a["loc"].values() for j in group)
            assert sorted(a["ids"])==sorted(b["ids"])
            return result
    raise ValueError("no matched instruction verbs")


def rowmap(t,chat,prom):
    pre = t["prefix"]
    ids = chat["ids"][0].tolist()
    n = len(prom["ids"])
    assert ids[0]==151653 and ids[1:n+1]==prom["ids"] and ids[n+1]==151645
    d = {key:[pre+1+i for i in ix] for key,ix in prom["loc"].items()}
    d.update(named=d["target"]+d["other"],read_all=list(range(pre+1,pre+n+1)))
    return d


def make_chat(e,p,prom,qs):
    t = make(e,p,prom["text"],True)
    t["grid"] = p["grid"]
    chat = template(e,t,prom["text"],RECORD,list(qs.values()),True)
    return t,chat,rowmap(t,chat,prom)


def check_native(domain,p,old):
    key = tensor_hash(p["visual"])
    if domain=="fruit":
        assert old["meta"]["392"]["native"]==key
    else:
        assert old["arms"]["full"]["visual"]==key
    return key


@torch.inference_mode()
def main(reverse=False):
    model,domain,shard = sys.argv[1:]
    ids = parents()
    base = ids[2 if model=="7B" else 1]
    idx,stride = (0,1) if shard=="all" else (int(shard),2)
    h = read(base)
    assert h["n"]==(19 if domain=="fruit" else 60)
    assert domain=="fruit" or model=="7B"
    qs,words = scenario(domain)
    jobs = (images(ids[0]) if domain=="fruit" else panel(ids[0]))[idx::stride]
    prev = read_jsonl(parent_file(base,"read.jsonl"))[idx::stride]
    e,rd = setup(model,ids,words)
    assert list(words)==h["words"]
    cues = prompts(e.tokenizer,domain,reverse)
    if reverse:
        anchor = read(ids[3 if model=="7B" else 2])
        assert anchor["model"]==model and anchor["domain"]==domain and anchor["shard"]==shard
        assert anchor["cues"]==prompts(e.tokenizer,domain)
        for mode,cue in cues.items():
            ref = anchor["cues"][mode]
            assert sorted(cue["ids"])==sorted(ref["ids"])
            for area,ix in cue["loc"].items():
                assert [cue["ids"][i] for i in ix]==[ref["ids"][i] for i in ref["loc"][area]]
    prefix = cues["attend"]["text"]
    pure = {}
    checks = []
    storage = []
    begin = time.monotonic()
    with (OUT/"questions.jsonl").open("x") as file:
        for i,(r,old) in enumerate(zip(jobs,prev,strict=True)):
            expired()
            assert old["ticket"]==r["ticket"] and old["sha256"]==r["sha256"]
            p = e.prepare(load_rgb(r),392,taps=(16,),prompt=prefix)
            repair = recover(e,p)
            vis = check_native(domain,p,old)
            if not i:
                chats = {k:make_chat(e,p,v,qs) for k,v in cues.items()}
                t,c,loc = chats["attend"]
                alt,d,u = chats["ignore"]
                assert c["tail"]==d["tail"] and c["start"]==d["start"] and loc==u
                assert torch.equal(c["pos"],d["pos"]) and torch.equal(t["before"],alt["before"])
            v,ix = representation(p["visual"],"full")
            ctx = contexts(e,chats["attend"][0],v,ix)
            answers = {}
            for cue,(t,chat,loc) in chats.items():
                states = write(e,ctx,chat)
                a,b = states["blind"],states["evict"]
                raw = {}
                for name in METHODS:
                    state = states[name] if name in states else patch(a,b,loc[name])
                    if name=="blind" and cue in pure:
                        raw[name] = pure[cue]
                    else:
                        raw[name] = decode(rd,chat,state)
                        if name=="blind":
                            pure[cue] = raw[name]
                    if not i:
                        storage.append(dict(mode=cue,method=name,conditioned=len(loc[name]) if name in loc else None,
                                            **cost(state)))
                    del state
                if not i:
                    audit = unsplit(e,rd,t,v,ix,chat,{k:raw[k] for k in ("blind","evict","live")})
                    checks.extend(dict(cue=cue,**x) for x in audit)
                answers[cue] = raw
                del a,b,states
            del ctx
            row = dict(ticket=r["ticket"],sha256=r["sha256"],visual=vis,repair=repair,answers=answers)
            print(json.dumps(row,allow_nan=False,separators=(",",":")),file=file,flush=True)
            if not i%2:
                print(i+1,len(jobs),round(time.monotonic()-begin,2))
    save("summary.json",dict(inputs=ids,base=base,model=model,domain=domain,shard=shard,n=len(jobs),reversed=reverse,
                   tokens=rd.ids,words=words,keys=list(qs),questions=qs,cues=cues,record=RECORD,cap=10,
                   methods=METHODS,modes=MODES,storage=storage,checks=checks,rows=loc,
                   chats={k:dict(chat=c["chat"],history=c["history"]) for k,(t,c,w) in chats.items()},
                   peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
