"""NO02. Recoverability of real inventories from a fixed set of means."""
import json,sys,time
import torch

from attentionqa.decode import access
from attentionqa.mass import representation
from common import OUT,expired,save,parent_file,read_jsonl
from engine import tensor_hash
from fruitqa.design import KEYS,WORDS,images,qa
from fruitqa.read import setup,templates,infer
from locofields.data import load_rgb
from multitask.precision import recover
from scorecard import parents,read

METHODS = ("mean","post","visual","both","corner","repeat","reorder","raster")
WEIGHT = ("post","visual","both")


def formats(v):
    m,top = representation(v,"mean")
    z,indices = representation(v,"raster")
    cell = (indices//28)*7+(indices%14)//2
    compact,anchors = representation(v,"repeat")
    assert torch.equal(z,m[cell]) and torch.equal(anchors,top.repeat_interleave(4))
    assert torch.equal(torch.sort(top[cell]).values,anchors)
    for arm in METHODS:
        if arm=="repeat":
            yield arm,compact,anchors
        elif arm=="reorder":
            yield arm,z,top[cell]
        elif arm=="raster":
            yield arm,z,indices
        else:
            yield arm,m,top+15 if arm=="corner" else top


@torch.inference_mode()
def main():
    model, = sys.argv[1:]
    ids = parents()
    prev = ids[0]
    h = read(prev)
    assert h["model"]==model and h["prompts"]==qa() and h["words"]==list(WORDS)
    old = read_jsonl(parent_file(prev,"read.jsonl"))
    rows = images(h["panel"])
    e,rd = setup(model,ids,WORDS)
    assert rd.ids==h["tokens"]
    questions = list(qa().values())
    begin = time.monotonic()
    with (OUT/"mass.jsonl").open("x") as f:
        for i,(r,base) in enumerate(zip(rows,old,strict=True)):
            expired()
            assert r["sha256"]==base["sha256"] and base["ticket"]==r["ticket"]
            im = load_rgb(r)
            p = e.prepare(im,392,taps=(16,),prompt=questions[0])
            p["repair"] = recover(e,p)
            assert p["repair"]==base["meta"]["392"]["repair"]
            assert tensor_hash(p["visual"])==base["meta"]["392"]["native"]
            ts = templates(e,p,im,questions,True,WORDS,not i)
            assert [t["template"] for t in ts]==base["arms"]["mean"]["templates"]
            pre, = {t["prefix"] for t in ts}
            out = {}
            for arm,v,ix in formats(p["visual"]):
                if arm in WEIGHT:
                    with access(e,arm,pre,len(ix)) as calls:
                        result = infer(rd,p,ts,v,ix,arm,False)
                    assert len(calls)==max(len(t["tokens"]) for t in result["answers"])
                    result["calls"] = calls
                else:
                    result = infer(rd,p,ts,v,ix,arm,not i)
                if arm in ("mean","raster"):
                    assert result==base["arms"][arm]
                out[arm] = result
            if not i:
                m,top = representation(p["visual"],"mean")
                with access(e,"mean",pre,len(top)):
                    baseline = infer(rd,p,ts,m,top,"mean",False)
                assert baseline==out["mean"]
            print(json.dumps(dict(ticket=r["ticket"],arms=out),separators=(",",":"),allow_nan=False),file=f,flush=True)
            print(i+1,len(rows),rd.calls,round(time.monotonic()-begin,1))
    save("summary.json",dict(inputs=ids,panel=h["panel"],n=len(rows),model=model,methods=METHODS,
                             tokens=rd.ids,checks=rd.checks,calls=rd.calls,keys=KEYS,
                             peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
