"""OK02. New-axis input and visual question order replicated from OK01."""
from queryfields.read import (Model,ENV,digest,plain,inputs,decode,native,query_rows,
                              options,KEYS,LETTERS,SETS,CAP,external)
import json
import time
import torch

from common import OUT,save,expired
from multitask.panel import rgb
from queryfields.rotation import axis,clockwise,change_words,prompts,NATIVE
from scorecard import read,parents


def setup(e,ref):
    q,text = {},{}
    for c in SETS:
        q[c],text[c] = {},{}
        for k,s in prompts(c).items():
            p = options(e.tok,dict(prompt=s,answers=LETTERS))
            assert p["suffix"]==[[u] for u in e.letters]
            assert (p==ref[c][k]) == k.startswith("kind")
            q[c][k] = p
        for j in range(-1,4):
            intro = "" if j<0 else change_words(c,external(c,j))
            text[c][str(j)] = {}
            for k,s in prompts(c).items():
                p = plain(e,intro+s)
                for i,a in enumerate(LETTERS):
                    assert e.tok(p["text"]+" "+a).input_ids==p["ids"]+[e.letters[i]]
                text[c][str(j)][k] = decode(e,inputs(e,p,None)[1])[0]
    save("templates.json",q)
    save("text.json",text)
    return q


@torch.inference_mode()
def main():
    ids = parents()
    assert read(ids[5])["inputs"]==ids[:5]
    prev = read(ids[4])
    rows = query_rows(ids[0])
    e = Model(ids[1])
    e.letters = prev["vocab"]
    assert e.audit==prev["audit"] and CAP==prev["cap"]
    qs = setup(e,read(ids[4],"templates.json"))
    start = time.monotonic()
    checks = []
    with (OUT/"read.jsonl").open("x") as f:
        for j,r in enumerate(rows):
            expired()
            c = r["category"]
            im = clockwise(rgb(r))
            pix,vis,z = e.image(im)
            record = dict(ticket=r["ticket"],category=c,image=r["sha256"],axis=axis(c),rgb=digest_bytes(im),
                          pix=digest(pix),clip=digest(vis),arms={})
            for arm,v in dict(q64=z[64],q256=z[256],reverse64=z[64].flip(0)).items():
                answers = {}
                for k in KEYS:
                    ix,x = inputs(e,qs[c][k],v)
                    answers[k],s = decode(e,x)
                    if j==0 and arm in ("q64","q256"):
                        checks.append(dict(task=k, **native(e,pix,len(v),ix,x,s,answers[k])))
                record["arms"][arm] = dict(k=len(v),rep=digest(v),answers=answers)
            assert tuple(record["arms"])==NATIVE
            print(json.dumps(record,allow_nan=False,separators=(",",":")),file=f,flush=True)
            print(j+1,len(rows),round(time.monotonic()-start,2),flush=True)
    save("summary.json",dict(inputs=ids,n=len(rows),env=ENV,vocab=e.letters,cap=CAP,
         questions={c:prompts(c) for c in SETS},checks=checks,visual_qa=len(rows)*len(NATIVE)*6,
         text_qa=6*5*6,peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))


def digest_bytes(im):
    from common import sha
    return sha(im.tobytes())


if __name__=="__main__":
    main()
