"""NU02. Frozen function transfer from unlabeled Real-IAD views to unknown questions."""
import json
import sys
import time
from contextlib import nullcontext

import torch
from PIL import Image

from attentionqa.decode import access
from attentionqa.mass import representation
from common import OUT,expired,save,parent_file,read_jsonl,sha
from contrast.language import Sharded
from engine import Engine,tensor_hash
from fruitqa.design import WORDS,images,qa
from fruitqa.read import templates,setup
from learnmerge.pooling import from_state
from locofields.data import load_rgb
from multitask.panel import panel,rgb
from multitask.precision import recover
from multitask.vqa import Answer,template
from scorecard import parents,read

MODES = ("mean.state","mean.change","both.state","both.change")


def fitcheck(inputs):
    ref = None
    features = {}
    for method,run in zip(MODES,inputs,strict=True):
        m = read(run)
        assert m["run"]=="train" and m["model"]=="3B" and m["steps"]==128
        assert m["arm"]+"."+m["loss"]==method and m["parameters"]==170
        assert m["weight_sha"]==sha(parent_file(run,"weights.json").read_bytes())
        assert m["input_sha"]==sha(parent_file(run,"inputs.json").read_bytes())
        key = {k:m[k] for k in ("seed","tasks","depths","prompts","sequence","input_sha","fit","check","counts")}
        if ref is None:
            ref = key
        assert ref==key
        features[method] = read(run,"weights.json")
    return features,read(inputs[0],"inputs.json")


def transform(e,rd,p,ts,v,ix,arm,cap):
    pre, = {t["prefix"] for t in ts}
    assert len(ix)==49 and arm in ("mean","both")
    with access(e,"both",pre,len(ix)) if arm=="both" else nullcontext() as calls:
        out = rd.run(p,ts,v,ix,arm,cap=cap)
    assert not calls or len(calls)==max(len(z["tokens"]) for z in out)
    return out


@torch.inference_mode()
def main():
    model,task,part = sys.argv[1:]
    assert model in ("3B","7B") and task in ("fruit","multi") and part in ("all","pilot","rest")
    inputs = parents()
    index = 2 if model=="7B" else 1
    base = inputs[index]
    training = inputs[index+1:index+5]
    weights,trainrows = fitcheck(training)
    meta = read(base)
    assert meta["model"]==model and meta["panel"]==inputs[0]
    if task=="multi":
        rows = panel(inputs[0],part)
        source = {r["id"]:r for r in read_jsonl(parent_file(base,"answers.jsonl"))}
        e = Engine() if model=="3B" else Sharded(read(inputs[1])["source"])
        rd = Answer(e)
        cap = 8
    else:
        assert part=="all"
        rows = images(inputs[0])
        source = {r["ticket"]:r for r in read_jsonl(parent_file(base,"mass.jsonl"))}
        e,rd = setup(model,inputs,WORDS)
        cap = 10
    assert meta["tokens"]==rd.ids and len(source)==meta["n"]
    nets = {k:from_state(weights[k],e.device) for k in MODES}
    trainfiles = {r["file"] for r in trainrows}
    trainpixels = {r["pixels"] for r in trainrows}
    assert len(trainfiles)==len(trainpixels)==96
    checked = 0
    t0 = time.monotonic()
    with (OUT/"answers.jsonl").open("x") as f:
        for i,r in enumerate(rows):
            expired()
            key = r["id"] if task=="multi" else r["ticket"]
            orig = source[key]
            im = rgb(r) if task=="multi" else load_rgb(r)
            assert r["sha256"] not in trainfiles and sha(im.tobytes()) not in trainpixels
            if task=="multi":
                im = im.resize((392,392),Image.Resampling.BICUBIC)
                p = e.prepare(im,392,taps=(16,))
                p["repair"] = recover(e,p)
                ts = [template(e,p,im,q["prompt"],not i) for q in r["questions"]]
                assert orig["image"]==r["sha256"] and tensor_hash(p["visual"])==orig["visual"]
                assert orig["questions"]==[q["id"] for q in r["questions"]]
                assert orig["template"]==[t["template"] for t in ts]
            else:
                qs = list(qa().values())
                p = e.prepare(im,392,taps=(16,),prompt=qs[0])
                p["repair"] = recover(e,p)
                ts = templates(e,p,im,qs,True,WORDS,not i)
                assert orig["arms"]["mean"]["templates"]==[t["template"] for t in ts]
            m,idx = representation(p["visual"],"mean")
            record = dict(key=key,source=r["sha256"],native=tensor_hash(p["visual"]),
                          pooled=tensor_hash(m),selected=idx.tolist(),repair=p["repair"],
                          templates=[t["template"] for t in ts],arms={})
            for arm in ("mean","both"):
                ctrl = orig["arms"][arm]
                assert ctrl["content"]==record["pooled"] and ctrl["selected"]==record["selected"]
                if i==0:
                    check = transform(e,rd,p,ts,m,idx,arm,cap)
                    assert check==ctrl["answers"]
                    checked+=len(check)
            for method,op in nets.items():
                arm = method.split(".")[0]
                v,ix = op(p["visual"])
                assert torch.equal(idx,ix) and torch.isfinite(v).all()
                z = transform(e,rd,p,ts,v,ix,arm,cap)
                cos = torch.nn.functional.cosine_similarity(m.float(),v.float()).mean().item()
                record["arms"][method] = dict(content=tensor_hash(v),answers=z,cos=cos,
                              scale=(v.float().norm()/m.float().norm()).item(),
                              delta=((v.float()-m.float()).norm()/m.float().norm()).item())
            print(json.dumps(record,separators=(",",":"),allow_nan=False),file=f,flush=True)
            if i%6==0:
                print(i+1,len(rows),rd.calls,round(time.monotonic()-t0,2))
    assert rd.calls==2+len(rows)*len(MODES)
    save("summary.json",dict(inputs=inputs,model=model,task=task,part=part,cap=cap,panel=inputs[0],
         base=base,training=training,n=len(rows),calls=rd.calls,tokens=rd.ids,methods=MODES,
         controls=checked,overlap=0,peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
