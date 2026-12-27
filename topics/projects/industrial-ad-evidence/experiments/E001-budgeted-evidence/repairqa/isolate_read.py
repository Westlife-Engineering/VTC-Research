"""NQ03. Separate marker and position contributions from direct image access."""
import json,time
from PIL import Image

import torch

from attentionqa.mass import representation
from common import OUT,expired,save,parent_file,read_jsonl
from engine import tensor_hash
from fruitqa.read import LIMIT,setup,templates
from locofields.data import load_rgb
from multitask.precision import recover
from repairqa.control import TOKENS
from repairqa.isolate import readers,prompts,ROWS,PLAIN,VIS,METHODS
from repairqa.visibility import visibility,strip
from scorecard import parents,read


@torch.inference_mode()
def main():
    ids=parents()
    rows,good=readers(ids[0])
    prev=read(ids[0])["inputs"][1]
    raw={r["ticket"]:r for r in read_jsonl(parent_file(prev,"control.jsonl"))}
    e,rd=setup("7B",ids,TOKENS)
    assert rd.ids==read(prev)["tokens"]
    qs=prompts()
    elapsed=time.monotonic()
    checks=[]
    def evaluate(p,ts,v,ix,name,mode):
        if mode=="native":
            answers=rd.run(p,ts,v,ix,name,cap=LIMIT)
            return dict(answers=answers)
        with visibility(e,mode,ts[0]["prefix"],len(ix)) as lengths:
            answers=rd.run(p,ts,v,ix,name,cap=LIMIT)
        assert len(lengths)==max(len(a["tokens"]) for a in answers)
        return dict(answers=answers,steps=lengths)
    with (OUT/"access.jsonl").open("x") as f:
        for i,r in enumerate([*rows,good,None]):
            expired()
            tag=r["ticket"] if r else "gray"
            im=load_rgb(r) if r else Image.new("RGB",(392,392),(127,127,127))
            p=e.prepare(im,392,taps=(16,),prompt=qs[0])
            p["repair"]=recover(e,p)
            ts=templates(e,p,im,qs,True,TOKENS,not i)
            pre,={u["prefix"] for u in ts}
            assert pre==p["prefix"] and p["n"]==196
            old=raw.get(tag)
            assert bool(old)==(i<len(rows))
            if i==0:
                zero=templates(e,p,None,qs,False,TOKENS,True)
                empty=p["visual"][:0]
                none=torch.empty((0,),device=e.device,dtype=torch.long)
                stripped={}
                for kind in PLAIN:
                    templ=[strip(t,z,kind) for t,z in zip(ts,zero,strict=True)]
                    answers=rd.run(p,templ,empty,none,kind,cap=LIMIT)
                    stripped[kind]=dict(answers=answers,text=[t["text"] for t in templ],
                           positions=[t["pos"][0,0].tolist() for t in templ])
                assert rd.run(p,zero,empty,none,"native",cap=LIMIT)==stripped["text"]["answers"]
                save("text.json",stripped)
            out={}
            for name in METHODS:
                v,ix=representation(p["visual"],name)
                h=tensor_hash(v)
                if old:
                    batches=old["arms"][name]
                    assert h==batches[0]["content"] and ix.tolist()==batches[0]["selected"]
                    hashes=[t for s in batches for t in s["templates"]]
                    assert [hashes[j] for j in ROWS]==[t["template"] for t in ts]
                modes=VIS if old else ("native","sealed","only_end","skip_end")
                if i>0 and old:
                    # The sealed-all equality and 4-D no-op are checked on two
                    # distinct bags, the zero row input and multiple controls.
                    if i>=2:
                        modes=("native","sealed","only_end","skip_end")
                runs={mode:evaluate(p,ts,v,ix,name,mode) for mode in modes}
                out[name]=dict(content=h,selected=ix.tolist(),modes=runs)
                if i==0:
                    assert evaluate(p,ts,v,ix,name,"native")==runs["native"]
                    zero_rows=torch.zeros_like(v)
                    blank={m:evaluate(p,ts,zero_rows,ix,name,m) for m in VIS}
                    save("zero-"+name+".json",blank)
                    checks.append(dict(name=name,pre=pre,k=len(ix)))
            print(json.dumps(dict(ticket=tag,inputs=out,repair=p["repair"]),allow_nan=False,
                             separators=(",",":")),file=f,flush=True)
            print(i+1,tag[:4],rd.calls,round(time.monotonic()-elapsed,1))
    save("summary.json",dict(inputs=ids,n=len(rows),model="7B",calls=rd.calls,cap=LIMIT,
            words=TOKENS,tokens=rd.ids,prompts=qs,checks=checks,
            peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=="__main__":
    main()
