"""NK02. Let the same frozen model use its own transcription to verify printed codes."""
import json
import sys
import time

import torch

from attentionqa.mass import representation
from batchcode.design import restore,synth,base
from batchcode.read import templates,WORDS
from batchcode.score import interpret,YN,ORDER
from common import OUT,expired,save,sha,parent_file,read_jsonl
from contrast.language import Sharded
from engine import Engine,IMAGE_TOKEN,tensor_hash
from multitask.vqa import Answer
from scorecard import parents,read

METHODS = ("visual.record","visual.gold","visual.flip","text.record","text.gold","text.flip",
           "test.record","test.gold","test.flip")


def header(text,logic=False):
    if not text:
        return "The two white labels were unreadable.\n"
    x,y = text.split()
    if logic:
        return "The numbers on the two white labels are "+("identical" if x==y else "different")+".\n"
    return f"The left white label shows {x}. The right white label shows {y}.\n"


def notes(d,entry,prev):
    # The actual one-call reading is independent of the later verification questions.
    rendered = prev["arms"]["mean"]["answers"][2]["raw"]
    a,b = entry["selection"]
    gold = entry["goals"]["both"]
    flipped = d["codes"][a]+" "+d["codes"][1-b]
    assert sum(i!=j for i,j in zip(gold,flipped,strict=True))==1
    return {"record":interpret("both",rendered),"gold":gold,"flip":flipped}


def make(e,p,text,visual,im=None):
    body = ([dict(type="image",image=im)] if visual else [])+[dict(type="text",text=text)]
    tpl = e.processor.apply_chat_template([dict(role="user",content=body)],tokenize=False,add_generation_prompt=True)
    raw = e.tokenizer.encode(tpl,add_special_tokens=False)
    assert raw.count(IMAGE_TOKEN)==int(visual)
    j = raw.index(IMAGE_TOKEN) if visual else 0
    n = p["n"] if visual else 0
    expanded = raw[:j]+[IMAGE_TOKEN]*n+raw[j+1:] if visual else raw
    ids = torch.tensor([expanded],device=e.device)
    mask = torch.ones_like(ids)
    grid = p["grid"] if visual else None
    pos = e.model.get_rope_index(ids,image_grid_thw=grid,attention_mask=mask)[0]
    emb = e.model.get_input_embeddings()(ids)
    t = dict(ids=ids,mask=mask,pos=pos,text=len(expanded)-n,n=n,prefix=j,template=sha(tpl.encode()))
    if visual:
        assert j==p["prefix"]
        if im is not None:
            target = e.inputs(im,392,text)
            assert torch.equal(target["ids"],ids) and torch.equal(target["pixels"],p["pixels"])
        t.update(before=emb[:,:j],after=emb[:,j+n:])
    else:
        assert torch.equal(pos,torch.arange(len(raw),device=e.device)[None,None].expand_as(pos))
        t.update(bare=emb)
    return t


def run_fields(e,rd,im,p,entry,obs,d,check):
    v,ix = representation(p["visual"],"mean")
    assert tensor_hash(v)==obs["arms"]["mean"]["content"]
    if check:
        old = templates(e,im,p,d)
        baseline = rd.run(p,old,v,ix,"mean")
        assert baseline==obs["arms"]["mean"]["answers"]
    prompts = {r["key"]:r["prompt"] for r in d["questions"]}
    memory = notes(d,entry,obs)
    out = {}
    for k in METHODS:
        mode,origin = k.split(".")
        txt = header(memory[origin],mode=="test")
        keys = ORDER if mode=="test" else YN
        work = [make(e,p,txt+prompts[r],mode=="visual",im if check else None) for r in keys]
        a,b = (v,ix) if mode=="visual" else (v[:0],ix[:0])
        answers = rd.run(p,work,a,b,k,(0,len(keys)-1) if mode=="visual" and check else (),cap=12)
        out[k] = dict(header=txt,templates=[t["template"] for t in work],text=[t["text"] for t in work],
                      slots=len(b),keys=keys,answers=answers)
    return out


@torch.inference_mode()
def main():
    model = sys.argv[1]
    assert model in ("3B","7B")
    ids = parents()
    origin = read(ids[0])
    assert origin["model"]==model and origin["words"]==list(WORDS)
    data = restore(origin["inputs"][0])
    raw = iter(read_jsonl(parent_file(ids[0],"runs.jsonl")))
    e = Engine() if model=="3B" else Sharded(read(ids[1])["source"])
    rd = Answer(e)
    rd.ids = origin["tokens"]
    assert all([i]==e.tokenizer.encode(u,add_special_tokens=False) for i,u in zip(rd.ids,WORDS,strict=True))
    rd.letter = torch.tensor(rd.ids,device=rd.head)
    start = time.monotonic()
    with (OUT/"recheck.jsonl").open("x") as f:
        for i,(r,d) in enumerate(data):
            rgb = base(r)
            for j,t in enumerate(d["entries"]):
                expired()
                prior = next(raw)
                im = synth(rgb,d,t["size"],t["selection"])
                assert sha(im.tobytes())==t["image"]==prior["image"]
                p = e.prepare(im,392,prompt=d["questions"][0]["prompt"])
                assert tensor_hash(p["visual"])==prior["visual"]
                out = run_fields(e,rd,im,p,t,prior,d,i==0 and j in (0,4))
                print(json.dumps(dict(image=t["image"],arms=out),separators=(",",":"),allow_nan=False),file=f,flush=True)
                print(i,j,rd.calls,round(time.monotonic()-start,1))
    assert next(raw,None) is None
    save("summary.json",dict(inputs=ids,model=model,n=len(data),calls=rd.calls,methods=METHODS,
                             checks=rd.checks,cap=12,tokens=rd.ids,peak=[torch.cuda.max_memory_allocated(i)
                                 for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
