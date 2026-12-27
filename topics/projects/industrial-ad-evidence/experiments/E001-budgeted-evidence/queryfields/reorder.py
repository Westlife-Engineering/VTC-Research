"""OK03. Same 64 image embeddings and identical prompt, changed only by fixed permutations."""
from queryfields.read import (Model,digest,inputs,decode,query_rows,KEYS,CAP,options,LETTERS)
import json
import time
import torch
from common import OUT,save,expired,parent_file,read_jsonl
from multitask.panel import rgb
from queryfields.rotation import clockwise,prompts
from queryfields.design import six
from queryfields.order import sample,layout
from scorecard import parents,read


@torch.inference_mode()
def main():
    ids = parents()
    assert read(ids[8])["inputs"]==ids[:8]
    wanted = {t["ticket"] for t in sample(ids[0])}
    items = [r for r in query_rows(ids[0]) if r["ticket"] in wanted]
    assert len(items)==24
    z = layout()
    e = Model(ids[1])
    e.letters = read(ids[4])["vocab"]
    assert read(ids[4])["audit"]==e.audit
    start = time.monotonic()
    checks = []
    with (OUT/"read.jsonl").open("x") as f:
        for rot,source in enumerate((ids[4],ids[6])):
            templates = read(source,"templates.json")
            old = {r["ticket"]:r for r in read_jsonl(parent_file(source,"read.jsonl"))}
            for j,item in enumerate(items):
                expired()
                im = rgb(item)
                pix,clip,q = e.image(clockwise(im) if rot else im)
                c,t = item["category"],item["ticket"]
                p = old[t]
                assert item["sha256"]==p["image"] and p["pix"]==digest(pix) and p["clip"]==digest(clip)
                values = {}
                for a,ix in z.items():
                    v = q[64][ix]
                    prior = a in p["arms"]
                    if prior:
                        assert digest(v)==p["arms"][a]["rep"]
                        if j>0:
                            continue
                    answers = {}
                    for k in KEYS:
                        if not j:
                            text = (prompts if rot else six)(c)[k]
                            assert templates[c][k]==options(e.tok,dict(prompt=text,answers=LETTERS))
                        x = inputs(e,templates[c][k],v)[1]
                        answers[k] = decode(e,x)[0]
                        if prior:
                            prev = p["arms"][a]["answers"][k]
                            err = max(abs(u-w) for u,w in zip(prev["scores"],answers[k]["scores"],strict=True))
                            checks.append(dict(rot=rot,arm=a,key=k,match=prev["tokens"]==answers[k]["tokens"],
                                          diff=err))
                    if not prior:
                        values[a] = dict(rep=digest(v),answers=answers)
                assert len(values)==4
                print(json.dumps(dict(rot=rot,ticket=t,category=c,arms=values),
                         allow_nan=False,separators=(",",":")),file=f,flush=True)
                print(rot,j+1,round(time.monotonic()-start,2),flush=True)
    save("summary.json",dict(inputs=ids,checks=checks,n=len(items),qa=48*4*6,cap=CAP,
         layout=z,exact_embeddings=48,peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__=="__main__":
    main()
