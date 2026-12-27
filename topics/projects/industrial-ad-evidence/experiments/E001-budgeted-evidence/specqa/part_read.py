"""NT02. Verify identical sample/test labels with equal image positions and lengths."""
import json
import time
import torch

from batchcode.design import restore
from batchcode.read import WORDS
from common import OUT,expired,parent_file,read_jsonl,save
from contrast.language import Sharded
from engine import IMAGE_TOKEN,tensor_hash
from multitask.vqa import Answer
from pairingqa.run_pair import check,compress,decode
from scorecard import parents,read
from specqa.design import QUESTIONS
from specqa.parts import coverage,hybrid,LAYOUTS
from specqa.read import encode,templates


@torch.inference_mode()
def main():
    ids=parents()
    panel,asset,old,anchor=ids[:4]
    h=read(anchor)
    assert tuple(h["inputs"])==(panel,asset,old) and h["model"]=="7B"
    prior={r["image"]:r for r in read_jsonl(parent_file(old,"runs.jsonl")) if r["size"]==24}
    previous={(r["id"],r["case"][0]):r for r in read_jsonl(parent_file(anchor,"qa.jsonl"))
              if r["case"][0]==r["case"][1]}
    assert len(previous)==24
    e=Sharded(read(asset)["source"])
    rd=Answer(e)
    rd.ids=h["tokens"]
    rd.letter=torch.tensor(rd.ids,device=rd.head)
    checks=[];num=0;start=time.monotonic()
    with (OUT/"part.jsonl").open("x") as f:
        for r,d in restore(panel):
            views,images=encode(e,r,d,prior)
            ts,groups=templates(e,views)
            assert h["groups"]==groups
            assert h["templates"]==[dict(prompt=t["text_hash"],ids=tensor_hash(t["ids"]),length=t["text"]) for t in ts]
            masks=coverage(d["xy"])
            for i,p in enumerate(views):
                expired()
                oldrow=previous[r["id"],i]
                assert dict(images[i],selection=list(images[i]["selection"]))==oldrow["images"][0]==oldrow["images"][1]
                variants,energy=hybrid(p,masks)
                hashes={k:tensor_hash(x) for k,(x,ix) in variants.items()}
                answers={}
                for a in LAYOUTS:
                    pair=[dict(p,use=variants[k]) for k in a]
                    batch=[compress(t,pair,"use") for t in ts]
                    result=[None]*len(ts)
                    for q,(b,t) in enumerate(zip(batch,ts,strict=True)):
                        nonvis=t["ids"][0]!=IMAGE_TOKEN
                        assert torch.equal(b["bare"][:,nonvis],t["embedding"][:,nonvis])
                        assert torch.equal(b["pos"],t["pos"])
                        for u,k in enumerate(a):
                            assert torch.equal(b["bare"][0,t["ix"][u]],variants[k][0])
                    for g in groups:
                        seq=decode(rd,[batch[q] for q in g])
                        for q,y in zip(g,seq,strict=True):
                            result[q]=y
                    if num==0:
                        t=dict(ts[0],pixels=torch.cat([p["pixels"]]*2))
                        test=check(e,rd,t,batch[0],result[0],a=="FF")
                        assert test["err"]<.2
                        checks.append(dict(arm=a,**test))
                    answers[a]=result
                item=dict(id=d["id"],product=d["product"],case=[i,i],image=images[i],groups=masks,
                          xy=d["xy"],energy=energy,hashes=hashes,arms=answers)
                print(json.dumps(item,allow_nan=False,separators=(",",":")),file=f,flush=True)
                num+=1
                print(num,rd.calls,round(time.monotonic()-start,2),flush=True)
    save("summary.json",dict(inputs=ids,model="7B",checks=checks,tokens=rd.ids,words=WORDS,
          prompts=QUESTIONS,groups=groups,n=num,calls=rd.calls,cap=8,layouts=LAYOUTS,encodes=24,
          peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))


if __name__=="__main__":
    main()
