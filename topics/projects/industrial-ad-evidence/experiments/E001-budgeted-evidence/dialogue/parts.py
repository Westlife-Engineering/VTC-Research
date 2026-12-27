"""OB02. Transfer only a subset of contextualized text KV rows into an identical written transcript."""
from itertools import product
import sys
import time
import json

import torch

from attentionqa.mass import representation
from batchcode.recheck import make
from common import OUT,expired,save,parent_file,read_jsonl
from dialogue.cache import contexts,decode,template,write
from dialogue.read import FIELDS,WORDS,history
from engine import tensor_hash
from fruitqa.design import DECISIONS,images,qa
from fruitqa.read import setup
from locofields.data import load_rgb
from multitask.precision import recover
from scorecard import parents,read

FACTORS = tuple("".join(s) for s in product("01",repeat=3))
SINGLES = ("vision_end","begin3","last3","assistant3","stop2")
ARMS = (*FACTORS,*SINGLES)


def sites(ids,pre):
    """The written history ends at the first reply delimiter. pre includes vision start."""
    assert ids[0]==151653 and ids.count(151645)==2 and ids.count(151644)==1
    assert ids[-2:]==[151645,198]
    stop = ids.index(151645)
    answer = len(ids)-5
    assert ids[stop:stop+3]==[151645,198,151644]
    assert stop>7 and answer>=stop+5
    u = set(range(pre+1,pre+stop))
    r = set(range(pre+answer,pre+answer+3))
    all_ = set(range(pre,pre+len(ids)))
    b = all_-u-r
    groups = (u,b,r)
    out = {k:sorted(set().union(*(s for digit,s in zip(k,groups,strict=True) if digit=="1"))) for k in FACTORS}
    out.update(vision_end=[pre],begin3=sorted(u)[:3],last3=sorted(u)[-3:],
               assistant3=list(range(pre+answer-3,pre+answer)),stop2=[pre+answer+3,pre+answer+4])
    assert set(out["assistant3"])<=b and set(out["stop2"])<=b and set(out["111"])==all_
    return out


def patch(target,donor,rows):
    ids = {}
    def mix(a,b):
        assert a.shape==b.shape and a.device==b.device
        if a.device not in ids:
            ids[a.device] = torch.as_tensor(rows,dtype=torch.long,device=a.device)
        idx = ids[a.device]
        return a.index_copy(2,idx,b.index_select(2,idx))
    return tuple(tuple(mix(a,b) for a,b in zip(x,y,strict=True)) for x,y in zip(target,donor,strict=True))


def read_items(e,rd,r,prior,original,header,templates,foot):
    im = load_rgb(r)
    prompt = qa()["both"]
    follow = [qa()[k] for k in DECISIONS]
    p = e.prepare(im,392,taps=(16,),prompt=prompt)
    repair = recover(e,p)
    assert prior["meta"]["392"]["repair"]==repair and prior["meta"]["392"]["native"]==tensor_hash(p["visual"])
    t = make(e,p,prompt,True,im if not templates else None)
    t["grid"] = p["grid"]
    v,ix = representation(p["visual"],"full")
    ctx = contexts(e,t,v,ix)
    responses = {}
    pre = t["prefix"]
    same = None
    pre_diff = None
    for j,field in enumerate(dict.fromkeys((*FIELDS,history(prior,"full")))):
        expired()
        if field not in templates:
            chat = template(e,t,prompt,field,follow,True)
            assert all(header["templates"][field][k]==chat[k] for k in ("history","chat","start"))
            templates[field] = chat
        chat = templates[field]
        ids = chat["ids"][0].tolist()
        if len(e.tokenizer.encode(field,add_special_tokens=False))!=3:
            assert field not in FIELDS
            continue
        loc = sites(ids,pre)
        assert e.tokenizer.decode(ids[-5:-2])==field
        assert foot.setdefault("rows",loc)==loc and foot.setdefault("pre",pre)==pre
        states = write(e,ctx,chat)
        a,b = states["blind"],states["evict"]
        if not j:
            pre_diff = max((x[:,:,:pre]-y[:,:,:pre]).abs().max().item() for l,r_ in zip(a,b,strict=True)
                           for x,y in zip(l,r_,strict=True))
        choices = original["answers"]["full"][field]
        answers = {}
        for k in ARMS:
            if k=="000":
                answers[k] = choices["blind"]
                if not j:
                    assert decode(rd,chat,a)==answers[k]
            else:
                state = patch(a,b,loc[k])
                answers[k] = decode(rd,chat,state)
                if k=="111" and not pre_diff:
                    assert answers[k]==choices["evict"]
                del state
        del states,a,b
        responses[field] = answers
    return dict(ticket=r["ticket"],image=r["sha256"],prefix_error=pre_diff,answers=responses)


@torch.inference_mode()
def main():
    model,index = sys.argv[1:]
    index = int(index)
    ids = parents()
    pos = 2 if model=="7B" else 1
    prior,baseline = ids[pos:pos+2]
    h = read(baseline)
    assert h["prior"]==prior and h["index"]==index and h["stride"]==2 and h["model"]==model
    rows = images(ids[0])[index::2]
    old = read_jsonl(parent_file(prior,"read.jsonl"))[index::2]
    ref = read_jsonl(parent_file(baseline,"dialogue.jsonl"))
    e,rd = setup(model,ids,WORDS)
    begin = time.monotonic()
    templates,foot = {},{}
    with (OUT/"parts.jsonl").open("x") as file:
        for i,(r,z,b) in enumerate(zip(rows,old,ref,strict=True)):
            expired()
            assert r["ticket"]==z["ticket"]==b["ticket"] and r["sha256"]==b["image"]==z["sha256"]
            a = read_items(e,rd,r,z,b,h,templates,foot)
            print(json.dumps(a,allow_nan=False,separators=(",",":")),file=file,flush=True)
            print(i+1,len(rows),a["prefix_error"],round(time.monotonic()-begin,2))
    save("summary.json",dict(inputs=ids,prior=prior,baseline=baseline,model=model,index=index,stride=2,
                 n=len(rows),fields=FIELDS,arms=ARMS,cap=10,locations=foot,tokens=rd.ids,
                 peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
