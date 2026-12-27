"""OB01. Replay the same two-turn dialogues with and without carried visual states."""
import sys
import time
import json

import torch

from attentionqa.mass import representation
from batchcode.recheck import make
from common import OUT,expired,save,parent_file,read_jsonl
from dialogue.cache import contexts,cost,decode,template,unsplit,write
from engine import tensor_hash
from fruitqa.design import DECISIONS,KEYS,images,qa
from fruitqa.read import setup
from locofields.data import load_rgb
from multitask.precision import recover
from scorecard import parents,read

FIELDS = ("0 0","0 1","0 2","0 3","0 4","1 1","2 1","3 0")
SOURCES = ("full","mean")
ARMS = ("live","evict","late","blind")
WORDS = ("Yes","No")


def history(z,arm):
    return z["arms"][arm]["answers"][KEYS.index("both")]["raw"]


@torch.inference_mode()
def main():
    model,index,stride = sys.argv[1:]
    index,stride = int(index),int(stride)
    assert 0<=index<stride<=19
    ids = parents()
    prior = ids[1 if model=="3B" else 2]
    h = read(prior)
    assert h["panel"]==ids[0] and h["keys"]==list(KEYS) and h["model"]==model
    records = read_jsonl(parent_file(prior,"read.jsonl"))
    rows = images(ids[0])
    assert len(rows)==len(records)==19
    jobs = list(zip(rows,records,strict=True))[index::stride]
    prompt = qa()["both"]
    follow = [qa()[k] for k in DECISIONS]
    e,rd = setup(model,ids,WORDS)
    begin = time.monotonic()
    templates = {}
    checks = []
    costlog = []
    pure = {}
    calls = 0
    with (OUT/"dialogue.jsonl").open("x") as file:
        for i,(r,obs) in enumerate(jobs):
            expired()
            assert obs["ticket"]==r["ticket"] and obs["sha256"]==r["sha256"]
            im = load_rgb(r)
            p = e.prepare(im,392,taps=(16,),prompt=prompt)
            repair = recover(e,p)
            assert obs["meta"]["392"]["repair"]==repair and obs["meta"]["392"]["native"]==tensor_hash(p["visual"])
            t = make(e,p,prompt,True,im if not i else None)
            t["grid"] = p["grid"]
            data = dict(ticket=r["ticket"],image=r["sha256"],answers={})
            for arm in SOURCES:
                v,ix = representation(p["visual"],arm)
                old = obs["arms"][arm]
                assert old["content"]==tensor_hash(v) and old["selected"]==ix.tolist()
                assert old["templates"][KEYS.index("both")]==t["template"]
                ctx = contexts(e,t,v,ix)
                responses = {}
                for j,field in enumerate(dict.fromkeys((*FIELDS,history(obs,arm)))):
                    expired()
                    if field not in templates:
                        templates[field] = template(e,t,prompt,field,follow,True)
                    chat = templates[field]
                    states = write(e,ctx,chat)
                    assert tuple(states)==ARMS
                    reply = {}
                    for mode,state in states.items():
                        use = mode=="blind"
                        if use and field in pure and i>0:
                            reply[mode] = pure[field]
                        else:
                            out = decode(rd,chat,state)
                            calls += 1
                            if use:
                                assert pure.setdefault(field,out)==out
                            reply[mode] = out
                        if not i and not j:
                            costlog.append(dict(method=arm,mode=mode,**cost(state)))
                    if not i and not j:
                        checks.extend(unsplit(e,rd,t,v,ix,chat,reply))
                    responses[field] = reply
                    del state,states
                data["answers"][arm] = responses
                del ctx
            print(json.dumps(data,allow_nan=False,separators=(",",":")),file=file,flush=True)
            print(i+1,len(jobs),calls,round(time.monotonic()-begin,2))
    meta = {k:{f:v[f] for f in ("history","chat","start")} for k,v in templates.items()}
    save("summary.json",dict(inputs=ids,n=len(jobs),prior=prior,model=model,index=index,stride=stride,
            words=WORDS,tokens=rd.ids,fields=FIELDS,arms=ARMS,prompt=prompt,keys=DECISIONS,questions=follow,
            cap=10,checks=checks,storage=costlog,templates=meta,calls=calls,
            peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
