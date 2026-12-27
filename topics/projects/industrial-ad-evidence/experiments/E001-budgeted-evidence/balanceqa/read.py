"""OA01. No per-image annotation read here. All ordered digit combinations are controls."""
import json,time
from PIL import Image
import torch
from attentionqa.mass import representation
from balanceqa.design import PAIRS,NUMBERS,WORDS,SINGLE,PAIR,ARMS,note,load
from batchcode.recheck import make
from common import OUT,expired,save
from engine import tensor_hash
from fruitqa.read import setup
from locofields.data import load_rgb
from multitask.precision import recover
from pairingqa.run_pair import check,compress,decode,render
from scorecard import parents


def turns(images,body,mapping):
    assert not mapping
    content=[]
    for tag,im in zip(("First","Second"),images):
        content.extend([dict(type="text",text=tag+" bag: "),dict(type="image",image=im)])
    return [dict(role="user",content=content+[dict(type="text",text="\n"+body)])]


def encode(e,row):
    im=load_rgb(row).resize((392,392),Image.Resampling.BICUBIC)
    p=e.prepare(im,392,taps=(16,))
    p["im"]=im
    p["repair"]=recover(e,p)
    assert p["n"]==196
    for arm in ARMS:
        p[arm]=representation(p["visual"],arm)
    return p


def views(e,rd,pictures,prompts,verify,tests):
    ts=[render(e,pictures,q,make_turns=turns) for q in prompts]
    info=dict(hashes=[t["text_hash"] for t in ts],text=[t["text"] for t in ts])
    for arm in ARMS:
        batch=[compress(t,pictures,arm) for t in ts]
        out=decode(rd,batch)
        if verify:
            for j in (0,1):
                native=arm=="full" and not any(p["repair"] for p in pictures)
                result=check(e,rd,ts[j],batch[j],out[j],native)
                assert result["err"]<.2,result
                tests.append(dict(arm=arm,j=j,pictures=len(pictures),**result))
        info[arm]=dict(n=[t["text"] for t in batch],positions=[tensor_hash(t["pos"]) for t in batch],out=out)
    return info


def reference(e,rd):
    def case(q):
        ts=[make(e,None,t,False) for t in q]
        return dict(text=[t["text"] for t in ts],out=rd.run(None,ts,ts[0]["bare"][0,:0],ts[0]["ids"][0,:0],"text",cap=8))
    return dict(records=[dict(a=a,b=b,**case([note(a,b)+q for q in PAIR])) for a,b in NUMBERS],
                blind=case(PAIR),single=case(SINGLE))


@torch.inference_mode()
def main():
    ids=parents()
    groups=load(ids[0])
    e,rd=setup("7B",ids,WORDS)
    t0=time.monotonic()
    checks=[]
    save("controls.json",reference(e,rd))
    with (OUT/"groups.jsonl").open("x") as f:
        for g,rows in enumerate(groups):
            expired()
            pictures=[encode(e,r) for r in rows]
            signatures=[dict(ticket=r["ticket"],image=r["sha256"],repair=p["repair"],
                         hashes=[tensor_hash(p[k][0]) for k in ARMS]) for p,r in zip(pictures,rows)]
            singles=[views(e,rd,[p],SINGLE,not g and not j,checks) for j,p in enumerate(pictures)]
            direct=[]
            for i,j in PAIRS:
                expired()
                answer=views(e,rd,[pictures[i],pictures[j]],PAIR,not g and not direct,checks)
                direct.append(dict(i=i,j=j,**answer))
            print(json.dumps(dict(group=g,images=signatures,single=singles,direct=direct),
                             allow_nan=False,separators=(",",":")),file=f,flush=True)
            del pictures
            print(g+1,len(groups),rd.calls,round(time.monotonic()-t0,1))
    save("summary.json",dict(inputs=ids,n=len(groups),model="7B",words=WORDS,tokens=rd.ids,
                  arms=ARMS,pairs=PAIRS,numbers=NUMBERS,questions=PAIR,single=SINGLE,checks=checks,
                  calls=rd.calls,side=392,cap=8,peak=[torch.cuda.max_memory_allocated(i)
                                                   for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
