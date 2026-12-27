"""NB02. One question-only control per order shared between two real products."""
import json
import sys
import time

from PIL import Image
import torch

from attentionqa.mass import representation
from common import OUT,expired,save,sha
from contrast.language import Sharded
from engine import Engine,IMAGE_TOKEN,tensor_hash
from identical.freeze import restore
from multitask.prior import bare
from multitask.vqa import Answer,template
from scorecard import parents,read

CONTROL = ("text","gap","blank","compact")


def gap(e,t):
    # Keep both image delimiters and all language positions, omitting all visual keys.
    j = t["prefix"]
    n = t["n"]
    keep = t["ids"][0]!=IMAGE_TOKEN
    assert keep[:j].all() and keep[j+n:].all() and keep.sum()==t["text"]
    ids = t["ids"][:,keep]
    return dict(ids=ids,mask=t["mask"][:,keep],pos=t["pos"][:,:,keep],text=t["text"],
                bare=e.model.get_input_embeddings()(ids),template=tensor_hash(ids))


@torch.inference_mode()
def main():
    model,part = sys.argv[1:]
    assert model in ("3B","7B")
    ps = parents()
    frozen = ps[1 if model=="3B" else 2]
    jobs = restore(frozen,part)
    e = Engine() if model=="3B" else Sharded(read(ps[1])["source"])
    reader = Answer(e)
    img = Image.new("RGB",(392,392),(128,128,128))
    p = e.prepare(img,392)
    full,ids = representation(p["visual"],"full")
    avg,anchor = representation(p["visual"],"mean")
    assert torch.isfinite(full).all()
    begin = time.monotonic()
    with (OUT/"offsets.jsonl").open("x") as f:
        for i,(d,_) in enumerate(jobs):
            expired()
            ts = [template(e,p,img,v["prompt"],not i) for v in d["views"]]
            txt = [bare(e,v["prompt"]) for v in d["views"]]
            empty = [gap(e,t) for t in ts]
            u = dict(uid=d["uid"],templates=[t["template"] for t in ts],arms={})
            for name,t,v,ix in (("text",txt,full[:0],ids[:0]),("gap",empty,full[:0],ids[:0]),
                                ("blank",ts,full,ids),("compact",ts,avg,anchor)):
                check = (0,1) if len(ix) and i==0 else ()
                items = reader.run(p,t,v,ix,"full" if name=="blank" else name,check,cap=1)
                u["arms"][name] = dict(k=len(ix),scores=[a["scores"] for a in items],top=[a["tokens"][0] for a in items],
                                       template=[a["template"] for a in t],positions=[tensor_hash(a["pos"]) for a in t])
            print(json.dumps(u,separators=(",",":"),allow_nan=False),file=f,flush=True)
            if not i%12:
                print(i+1,len(jobs),round(time.monotonic()-begin,2))
    save("summary.json",dict(inputs=ps,frozen=frozen,model=model,part=part,n=len(jobs),cap=1,
                             checks=reader.checks,calls=reader.calls,tokens=reader.ids,
                             full=tensor_hash(full),compact=tensor_hash(avg)))


if __name__=="__main__":
    main()
