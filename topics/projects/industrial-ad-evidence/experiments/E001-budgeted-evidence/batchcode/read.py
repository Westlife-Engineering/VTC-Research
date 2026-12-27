"""NK01. One coded product, eleven independent answers at matched input budgets."""
import json
import sys
import time

import torch

from attentionqa.mass import representation
from batchcode.design import base,restore,synth,SEED
from common import OUT,expired,save,sha
from contrast.language import Sharded
from engine import Engine,tensor_hash
from multitask.regions import cells
from multitask.vqa import Answer
from reallocateqa.measure import pooling
from scorecard import parents,read

ARMS = ("full","mean","left","right","both","away","repeat")
WORDS = ("Yes","No",*list("0123456789"))


def spans(xy,k):
    assert k in ARMS[2:]
    (x,y),(u,v) = xy
    assert (x,u)==(3,11) and y==v and y in (5,7,9)
    # Refine one cell in each lateral column, on or two cells away from the tag.
    fine = [7*((y-1)//2)+j for j in (1,5)]
    shifted = [j+(14 if y<9 else -14) for j in fine]
    active = [fine[i] if k in (side,"both","repeat") else shifted[i] for i,side in enumerate(("left","right"))]
    # Each of two background 2x2 blocks contributes three saved positions.
    coarse = [[2,3,9,10],[38,39,45,46]]
    other = sorted(set(range(49))-set(sum(coarse,[]))-set(active))
    assert len(other)==39
    pieces = [(cells(g),cells(g)) for g in coarse]
    pieces += [(cells([i]),cells([i])) for i in other]
    pieces += [([i],cells([j])) for j in active for i in cells([j])]
    assert len(pieces)==49 and sorted(i for s,t in pieces for i in s)==list(range(196))
    return sorted(pieces,key=lambda s:s[0][0])


def formats(xy,visual):
    for name in ARMS:
        if name in ("full","mean"):
            v,ix = representation(visual,name)
        else:
            out,ix,scale = pooling(visual,spans(xy,name))
            v = out[int(name=="repeat")]
        yield name,v,ix


def templates(e,im,p,d):
    ts = []
    for q in d["questions"]:
        t = e.inputs(im,392,q["prompt"])
        assert torch.equal(t["pixels"],p["pixels"]) and torch.equal(t["grid"],p["grid"])
        prefix,n = t["prefix"],t["n"]
        assert prefix==p["prefix"] and n==196
        emb = e.model.get_input_embeddings()(t["ids"])
        pos = e.model.get_rope_index(t["ids"],t["grid"],attention_mask=t["mask"])[0]
        raw = e.tokenizer.encode(t["prompt_text"],add_special_tokens=False)
        for w in WORDS:
            assert raw+e.tokenizer.encode(w,add_special_tokens=False)==e.tokenizer.encode(t["prompt_text"]+w,add_special_tokens=False)
        ts.append(dict(ids=t["ids"],mask=t["mask"],text=t["text"],prefix=prefix,n=n,pos=pos,
                       before=emb[:,:prefix].clone(),after=emb[:,prefix+n:].clone(),template=sha(t["prompt_text"].encode())))
    return ts


@torch.inference_mode()
def main():
    model = sys.argv[1]
    ids = parents()
    assert model in ("3B","7B")
    data = restore(ids[0])
    e = Engine() if model=="3B" else Sharded(read(ids[1])["source"])
    rd = Answer(e)
    word = [e.tokenizer.encode(k,add_special_tokens=False) for k in WORDS]
    assert all(len(k)==1 for k in word)
    rd.ids = [w[0] for w in word]
    rd.letter = torch.tensor(rd.ids,device=rd.head)
    start = time.monotonic()
    with (OUT/"runs.jsonl").open("x") as f:
        for i,(r,d) in enumerate(data):
            rgb = base(r)
            ts = None
            for k,t in enumerate(d["entries"]):
                expired()
                im = synth(rgb,d,t["size"],t["selection"])
                assert sha(im.tobytes())==t["image"]
                p = e.prepare(im,392,prompt=d["questions"][0]["prompt"])
                assert torch.isfinite(p["visual"]).all()
                if ts is None:
                    ts = templates(e,im,p,d)
                assert torch.equal(ts[0]["ids"],p["ids"]) and torch.equal(ts[0]["pos"],p["pos"])
                row = dict(id=r["id"],image=t["image"],size=t["size"],selection=t["selection"],
                           template=[t["template"] for t in ts],visual=tensor_hash(p["visual"]),arms={})
                for a,v,ix in formats(d["xy"],p["visual"]):
                    check = (0,2,10) if not i and k in (0,4) and a in ("full","mean","both") else ()
                    out = rd.run(p,ts,v,ix,a,check,cap=12)
                    row["arms"][a] = dict(content=tensor_hash(v),selected=ix.tolist(),answers=out)
                print(json.dumps(row,separators=(",",":"),allow_nan=False),file=f,flush=True)
                print(i,k,rd.calls,round(time.monotonic()-start,1))
    save("summary.json",dict(inputs=ids,model=model,n=len(data),tokens=rd.ids,words=WORDS,cap=12,seed=SEED,
                             arms=ARMS,checks=rd.checks,calls=rd.calls,
                             peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
