"""NQ02. Read each prompt on every image. Metadata used only for pixel and template checks."""
import json,time
import torch
from attentionqa.mass import representation
from common import OUT,expired,save,parent_file,read_jsonl
from engine import tensor_hash
from fruitqa.read import LIMIT,setup,templates,infer
from locofields.data import load_rgb
from multitask.precision import recover
from repairqa.control import BRIDGE,SETTINGS,TOKENS,questions
from repairqa.design import KEYS,images,qa
from scorecard import parents,read


@torch.inference_mode()
def main():
    ids=parents()
    panel,_,prior=ids[:3]
    h=read(prior)
    assert h["model"]=="7B" and h["inputs"][0]==panel
    rows=images(panel)
    previous=read_jsonl(parent_file(prior,"read.jsonl"))
    e,rd=setup("7B",ids,TOKENS)
    assert [h["tokens"][h["words"].index(w)] for w in TOKENS]==rd.ids
    questions_=questions()
    slices=((0,10),(10,18),(18,26))
    start=time.monotonic()
    with (OUT/"control.jsonl").open("x") as f:
        for i,(r,before) in enumerate(zip(rows,previous,strict=True)):
            expired()
            assert r["ticket"]==before["ticket"] and r["sha256"]==before["sha256"]
            im=load_rgb(r)
            p=e.prepare(im,392,taps=(16,),prompt=qa()["part"])
            p["repair"]=recover(e,p)
            meta=before["meta"]["392"]
            assert meta["repair"]==p["repair"] and meta["native"]==tensor_hash(p["visual"])
            assert meta["pixels"]==tensor_hash(p["pixels"])
            ts=templates(e,p,im,questions_,True,TOKENS,not i)
            arms={}
            for k in ("full","mean"):
                v,ix=representation(p["visual"],k)
                old=before["arms"][k]
                assert old["selected"]==ix.tolist() and old["content"]==tensor_hash(v)
                assert all(ts[j]["template"]==old["templates"][KEYS.index(b)] for j,b in enumerate(BRIDGE))
                arms[k]=[infer(rd,p,ts[a:b],v,ix,k,not i) for a,b in slices]
            if not i:
                t=templates(e,p,None,questions_,False,TOKENS,True)
                blind=[infer(rd,p,t[a:b],v[:0],ix[:0],"blind",False) for a,b in slices]
                for j in (0,1):
                    ids0=t[j]["ids"]
                    ref=e.model.generate(input_ids=ids0,attention_mask=t[j]["mask"],do_sample=False,
                                         repetition_penalty=1.,max_new_tokens=LIMIT,use_cache=True)
                    assert ref[0,len(ids0[0]):].tolist()==blind[0]["answers"][j]["tokens"]
                save("blind-control.json",blind)
                assert len(rd.checks)==18
            print(json.dumps(dict(ticket=r["ticket"],arms=arms),separators=(",",":"),allow_nan=False),
                  file=f,flush=True)
            print(i+1,len(rows),rd.calls,round(time.monotonic()-start,1))
    save("summary.json",dict(inputs=ids,n=len(rows),model="7B",questions=questions_,settings=SETTINGS,
               slices=slices,tokens=rd.ids,words=TOKENS,cap=LIMIT,calls=rd.calls,checks=rd.checks,
               peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
