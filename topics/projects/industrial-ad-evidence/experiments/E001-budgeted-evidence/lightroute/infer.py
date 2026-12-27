"""RC00/01. No inter-question history. One unconstrained greedy token, plus word logits."""
import json
import sys
import time
from PIL import Image
import torch

from attentionqa.mass import representation
from common import OUT,expired,save
from engine import tensor_hash
from fruitqa.read import setup,templates
from lightroute.design import ASSET,D45,V03,QUESTIONS,WORDS,ARMS,panel
from multitask.precision import recover
from roles.data import load_rgb
from scorecard import parents


@torch.inference_mode()
def main():
    part,mode = sys.argv[1:]
    ids = parents()
    assert ids[:3]==[V03,ASSET,D45] and mode in ("native","route","joint")
    methods = ("full",) if mode=="native" else ARMS if mode=="route" else ("full",*ARMS)
    data = panel(part)
    if mode!="native":
        from lightroute.routes import routes, compress
        plans = routes(part)
    e,rd = setup("7B",ids,WORDS)
    start = time.monotonic()
    with (OUT/"pred.jsonl").open("x") as f:
        for i,r in enumerate(data):
            expired()
            im = load_rgb(r).resize((392,392),Image.Resampling.BICUBIC)
            p = e.prepare(im,392,taps=(16,),prompt=QUESTIONS[0])
            repair = recover(e,p)
            ts = templates(e,p,im,QUESTIONS,True,WORDS,i==0)
            v = p["visual"]
            item = dict(id=r["id"],rgb=r["rgb_sha256"],pixels=tensor_hash(p["pixels"]),
                        visual=tensor_hash(v),repair=repair,templates=[t["template"] for t in ts],arms={})
            if mode=="native":
                entries = {"full":representation(v,"full")}
            else:
                item["plans"] = plans[r["id"]]
                entries = compress(v,item["plans"])
                if mode=="joint":
                    entries = {"full":representation(v,"full"),**entries}
            assert tuple(entries)==methods
            for name,(u,idx) in entries.items():
                assert len(idx)==len(u)==(196 if name=="full" else 49)
                label = "repaired" if repair and name=="full" else name
                ans = rd.run(p,ts,u,idx,label,(0,1,2) if i==0 else (),cap=1)
                item["arms"][name] = dict(selected=idx.tolist(),content=tensor_hash(u),answers=ans)
            print(json.dumps(item,separators=(",",":"),allow_nan=False),file=f,flush=True)
            if i%8==0:
                print(i+1,len(data),rd.calls,round(time.monotonic()-start,2))
    assert rd.calls==len(data)*len(methods)
    save("summary.json",dict(inputs=ids,part=part,mode=mode,n=len(data),methods=methods,
         words=WORDS,prompts=QUESTIONS,cap=1,tokens=rd.ids,checks=rd.checks,calls=rd.calls,
         peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__=="__main__":
    main()
