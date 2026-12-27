"""NP01. Read only the anonymous 48-picture list, using common NO01 generation."""
import json,time
import torch
from common import OUT,expired,save
from engine import tensor_hash
from fruitqa.read import setup,templates,infer,LIMIT
from locofields.data import load_rgb
from liquidqa.panel import load
from liquidqa.protocol import formats,ARMS,WORDS,PROMPTS
from multitask.precision import recover
from revisitqa.anchor import paired
from scorecard import parents

def assess(e,rd,r,first):
    qs=list(PROMPTS.values())
    im=load_rgb(r)
    p=e.prepare(im,392,taps=(16,),prompt=qs[0])
    p['repair']=recover(e,p)
    ts=templates(e,p,im,qs,True,WORDS,first)
    assert torch.equal(ts[0]['ids'],p['ids']) and torch.equal(ts[0]['pos'],p['pos'])
    raw=p['visual']
    meta=dict(repair=p['repair'],native=tensor_hash(raw),pixels=tensor_hash(p['pixels']))
    _,anchor,order=next(paired(raw,raw.new_zeros(196)))
    out={}
    for method,v,ix in formats(raw):
        if method=='full':assert torch.equal(raw,v)
        if method=='mean2':assert torch.equal(anchor,v) and torch.equal(order,ix)
        out[method]=infer(rd,p,ts,v,ix,method,first)
    assert out['horizontal']['selected']==out['vertical']['selected']
    assert out['horizontal']['content']==out['left']['content']
    # In row-major order the right-column aggregate moves to the preceding row in the top-anchor arm.
    anchors=torch.tensor(out['vertical']['selected'],device=raw.device)
    remap=anchors-14*(anchors%2)
    assert torch.equal(remap.sort().values,ix)
    assert tensor_hash(v[torch.searchsorted(ix,remap)])==out['vertical']['content']
    if first:
        text=templates(e,p,None,qs,False,WORDS,True)
        control=infer(rd,p,text,v[:0],ix[:0],'blind',False)
        save('blind.json',control)
    return dict(ticket=r['ticket'],sha256=r['sha256'],meta=meta,arms=out)

@torch.inference_mode()
def main():
    ids=parents()
    rows=load(ids[0])
    e,rd=setup('7B',ids,WORDS)
    begin=time.monotonic()
    with (OUT/'read.jsonl').open('x') as f:
        for i,r in enumerate(rows):
            expired()
            o=assess(e,rd,r,i==0)
            print(json.dumps(o,separators=(',',':'),allow_nan=False),file=f,flush=True)
            if i%4==0:print(i+1,len(rows),rd.calls,round(time.monotonic()-begin,1),flush=True)
    save('summary.json',dict(inputs=ids,panel=ids[0],model='7B',n=len(rows),calls=rd.calls,tokens=rd.ids,
          prompts=PROMPTS,keys=list(PROMPTS),words=WORDS,methods=ARMS,cap=LIMIT,checks=rd.checks,
          peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))
if __name__=='__main__':main()
