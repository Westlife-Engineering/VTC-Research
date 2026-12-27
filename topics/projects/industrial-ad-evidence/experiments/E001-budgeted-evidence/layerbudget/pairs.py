"""PC04. Same MU pairs as PH, using the untouched Qwen processor, template and first-token vocabulary."""
import json
import sys
import time

import torch
from PIL import Image

from common import OUT,expired,save,parent_file,read_jsonl
from contrast.language import Sharded
from engine import Engine,tensor_hash
from identical.freeze import restore
from kvreduce.core import discrepancy
from layerbudget.columns import BANDS,REMOVED
from layerbudget.read import evaluate
from multitask.panel import rgb
from multitask.precision import recover
from multitask.vqa import template,Answer
from scorecard import parents,read


def methods(part):
    assert part in ("pilot","rest")
    return ("full","none","center","edges",*BANDS,*REMOVED,*(("front","back") if part=="rest" else ()),"mean")


def photo(e,rd,r,views,old,arms,audit):
    im = rgb(r).resize((392,392),Image.Resampling.BICUBIC)
    p = e.prepare(im,392,taps=(16,))
    fix = recover(e,p)
    ts = [template(e,p,im,v["prompt"],audit) for v in views]
    assert r["sha256"]==old["image"] and tensor_hash(p["visual"])==old["visual"]
    assert [t["template"] for t in ts]==old["template"]
    for key,value in (("ids","ids"),("pos","positions")):
        assert [tensor_hash(t[key]) for t in ts]==old[value]
    selected = []
    def capture(module,args,z):
        assert z.ndim==2 and z.shape[0]==2
        selected.append((z.float().softmax(-1)[:,rd.letter[:4]].sum(-1).tolist(),z.argmax(-1).tolist()))
    hook = e.model.lm_head.register_forward_hook(capture)
    try:
        y = evaluate(e,rd,p,ts,1,audit,arms)
    finally:
        hook.remove()
    stream = iter(selected)
    ans = {}
    for a in arms:
        v,top = next(stream)
        if audit and a!="mean":
            next(stream)  # all-length masked control, scored directly by evaluate()
        rows = y["answers"][a]
        assert [q["tokens"][0] for q in rows]==top
        ans[a] = dict(top=top,mass=v,scores=[q["scores"] for q in rows])
    assert not list(stream)
    for a in ("full","mean"):
        before = old["arms"][a]["answers"]
        check = discrepancy(y["answers"][a],[dict(w,tokens=w["tokens"][:1]) for w in before])
        assert check["max_error"]<.5
        y["checks"]["mu."+a] = check
    ans["native"] = dict(top=[q["tokens"][0] for q in old["arms"]["full"]["answers"]],
                         scores=[q["scores"] for q in old["arms"]["full"]["answers"]])
    result = dict(image=r["sha256"],visual=old["visual"],template=old["template"],repair=fix,
                  origin=y["origin"],arms=ans,checks=y["checks"])
    return result,y["details"]


@torch.inference_mode()
def main():
    model,part,fragment = sys.argv[1:]
    ids = parents()
    assert model in ("3B","7B")
    frozen = ids[0]
    raw = ids[1+int(model=="7B")]
    h = read(raw)
    assert (h["model"],h["frozen"],h["part"])==(model,frozen,part)
    jobs = restore(frozen,part)
    orig = read_jsonl(parent_file(raw,"cases.jsonl"))
    assert len(jobs)==len(orig)==h["n"]
    i,m = map(int,fragment.split("/"))
    assert 0<=i<m
    rd = Answer(Engine() if model=="3B" else Sharded(read(ids[1])["source"]))
    e = rd.e
    assert rd.ids==h["tokens"]
    begun = time.monotonic()
    arms = methods(part)
    counts,n = {},0
    with (OUT/"depth.jsonl").open("x") as f:
        for ix,((d,rs),old) in enumerate(zip(jobs,orig,strict=True)):
            expired()
            assert d["uid"]==old["uid"]
            if ix%m!=i:
                continue
            cases = []
            for r,t in zip(rs,old["cases"],strict=True):
                out,check = photo(e,rd,r,d["views"],t,arms,not n)
                counts = counts or check
                assert counts==check
                cases.append(out)
            assert cases[0]["template"]==cases[1]["template"] and cases[0]["visual"]!=cases[1]["visual"]
            assert cases[0]["arms"]["none"]==cases[1]["arms"]["none"]
            print(json.dumps(dict(uid=d["uid"],cases=cases),allow_nan=False,separators=(",",":")),file=f,flush=True)
            n += 1
            if n==1 or not n%5:
                print(n,ix,round(time.monotonic()-begun,3),flush=True)
    assert n==len(jobs[i::m])
    save("summary.json",dict(inputs=ids,panel=frozen,raw=raw,model=model,part=part,fragment=fragment,
         n=n,arms=arms,details=counts,depth=len(e.lm.layers),tokens=rd.ids,
         peak=[torch.cuda.max_memory_allocated(k) for k in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
