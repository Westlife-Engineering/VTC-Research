"""NT01. Paired visual standard, test item, independent copying and verification."""
import json
import sys
import time
import torch

from attentionqa.mass import representation
from batchcode.design import base,restore,synth
from batchcode.read import WORDS
from common import OUT,expired,parent_file,read_jsonl,save,sha
from contrast.language import Sharded
from engine import Engine,tensor_hash
from multitask.vqa import Answer
from pairingqa.run_pair import check,compress,decode,render
from scorecard import parents,read
from specqa.design import BITS,CASES,K,LAYOUTS,QUESTIONS,turns


def encode(e,r,d,prior):
    rgb=base(r)
    views=[]
    signatures=[]
    for ab in BITS:
        entry,=[u for u in d["entries"] if u["size"]==24 and tuple(u["selection"])==ab]
        im=synth(rgb,d,24,ab)
        old=prior[entry["image"]]
        assert old["id"]==r["id"] and entry["image"]==sha(im.tobytes())
        p=e.prepare(im,392,prompt=d["questions"][0]["prompt"])
        assert tensor_hash(p["visual"])==old["visual"]
        z={k:representation(p["visual"],a) for k,a in zip("FMR",("full","mean","raster"))}
        z["X"]=tuple(v[:0] for v in z["F"])
        for k,a in (("F","full"),("M","mean")):
            assert tensor_hash(z[k][0])==old["arms"][a]["content"]
            assert z[k][1].tolist()==old["arms"][a]["selected"]
        assert torch.equal(z["R"][0][z["M"][1]],z["M"][0])
        assert torch.equal(z["F"][1],z["R"][1])
        views.append(dict(im=im,grid=p["grid"],pixels=p["pixels"],variants=z))
        signatures.append(dict(selection=ab,image=entry["image"],
            hashes={a:dict(content=tensor_hash(v),ix=tensor_hash(ix)) for a,(v,ix) in z.items()}))
    return views,signatures


def templates(e,views):
    pair=[views[0],views[1]]
    ts=[render(e,pair,q,make_turns=turns) for q in QUESTIONS]
    groups={}
    for i,t in enumerate(ts):
        groups.setdefault(t["text"],[]).append(i)
        assert torch.equal(t["ix"],ts[0]["ix"])
        end=e.processor.apply_chat_template(turns([p["im"] for p in pair],QUESTIONS[i]),
            tokenize=False,add_generation_prompt=True,add_vision_id=False)
        for w in WORDS:
            assert e.tokenizer.encode(end+w,add_special_tokens=False)==(
                e.tokenizer.encode(end,add_special_tokens=False)+e.tokenizer.encode(w,add_special_tokens=False))
    return ts,[v[i:i+4] for v in groups.values() for i in range(0,len(v),4)]


@torch.inference_mode()
def main():
    model,=sys.argv[1:]
    inputs=parents()
    old=read(inputs[2])
    assert old["inputs"][0]==inputs[0] and old["model"]==model
    prior={r["image"]:r for r in read_jsonl(parent_file(inputs[2],"runs.jsonl")) if r["size"]==24}
    data=restore(inputs[0])
    assert len(data)==6 and len(prior)==24
    e=Engine() if model=="3B" else Sharded(read(inputs[1])["source"])
    rd=Answer(e)
    rd.ids=old["tokens"]
    assert [[u] for u in rd.ids]==[e.tokenizer.encode(a,add_special_tokens=False) for a in WORDS]
    rd.letter=torch.tensor(rd.ids,device=rd.head)
    start=time.monotonic()
    checks=[];signatures={};num=0
    with (OUT/"qa.jsonl").open("x") as f:
        for index,(r,d) in enumerate(data):
            views,images=encode(e,r,d,prior)
            ts,groups=templates(e,views)
            meta=[dict(prompt=t["text_hash"],ids=tensor_hash(t["ids"]),length=t["text"]) for t in ts]
            if not index:
                locked=meta
            assert meta==locked
            for i,j in CASES:
                expired()
                arms={}
                for a in LAYOUTS:
                    scenes=[dict(p,use=p["variants"][k]) for p,k in zip((views[i],views[j]),a,strict=True)]
                    batch=[compress(t,scenes,"use") for t in ts]
                    if not index and (i,j)==(0,0):
                        signatures[a]=[tensor_hash(b["pos"]) for b in batch]
                    ans=[None]*len(ts)
                    for group in groups:
                        parts=decode(rd,[batch[u] for u in group])
                        for q,y in zip(group,parts,strict=True):
                            ans[q]=y
                    assert all(b["text"]==t["text"]+sum(K[k] for k in a) for t,b in zip(ts,batch))
                    if not index and (i,j)==(0,1):
                        for q in (0,5):
                            test=check(e,rd,ts[q],batch[q],ans[q],a=="FF" and q==0)
                            assert test["err"]<.2
                            checks.append(dict(arm=a,q=q,**test))
                    arms[a]=ans
                rec=dict(id=r["id"],product=r["product"],case=[i,j],images=[images[i],images[j]],arms=arms)
                print(json.dumps(rec,separators=(",",":"),allow_nan=False),file=f,flush=True)
                num+=1
                if num%4==0:
                    print(num,rd.calls,round(time.monotonic()-start,1),flush=True)
    assert all(signatures[a]==signatures[a.replace("R","F")] for a in LAYOUTS)
    assert num==96
    save("summary.json",dict(inputs=inputs,model=model,checks=checks,tokens=rd.ids,words=WORDS,
          prompts=QUESTIONS,templates=locked,groups=groups,positions=signatures,n=num,
          calls=rd.calls,cap=8,layouts=LAYOUTS,encodes=24,
          peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
