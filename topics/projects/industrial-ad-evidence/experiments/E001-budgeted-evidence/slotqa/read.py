"""OC01. Bottles from revisions of the frozen development manifest only."""
import json,time
import torch
from attentionqa.mass import representation
from common import OUT,expired,save
from engine import tensor_hash
from fruitqa.read import setup,templates
from locofields.data import load_rgb
from multitask.precision import recover
from scorecard import parents
from slotqa.design import WORDS,METHODS,ALL,CAP,questions,panel,report,repair

def spatial(v,m):
    if m!='body':return representation(v,m)
    idx=torch.arange(196,device=v.device).reshape(14,14)[6:13,3:10].reshape(-1)
    return v[idx],idx

def one(e,rd,r,first):
    im=load_rgb(r)
    qs=list(questions().values())
    p=e.prepare(im,392,taps=(16,),prompt=qs[0])
    p['repair']=recover(e,p)
    ts=templates(e,p,im,qs,True,WORDS,first)
    assert torch.equal(ts[0]['ids'],p['ids']) and torch.equal(ts[0]['pos'],p['pos'])
    out={}
    for m in METHODS:
        v,ix=spatial(p['visual'],m)
        label='full' if m=='full' and p['repair'] is None else 'custom'
        a=rd.run(p,ts,v,ix,label,tuple(range(len(ts))) if first else (),cap=CAP)
        out[m]=dict(answers=dict(zip(questions(),a)),visual=tensor_hash(v),ix=ix.tolist(),
                    text=[t['text'] for t in ts],templates=[t['template'] for t in ts])
    if first:
        control=templates(e,p,None,qs,False,WORDS,True)
        ans=rd.run(p,control,v[:0],ix[:0],'blind',cap=CAP)
        save('blind.json',dict(answers=dict(zip(questions(),ans))))
        synthetic=[report(s)+repair(b) for s in ALL for b in (False,True)]
        ctrl=templates(e,p,None,synthetic,False,WORDS,True)
        ans=rd.run(p,ctrl,v[:0],ix[:0],'records',cap=CAP)
        save('records.json',{s:{k:a for k,a in zip(('action','reverse'),ans[2*i:2*i+2])}
                             for i,s in enumerate(ALL)})
    return dict(ticket=r['ticket'],sha256=r['sha256'],pixels=tensor_hash(p['pixels']),repair=p['repair'],arms=out)

@torch.inference_mode()
def main():
    ids=parents()
    rows=panel(ids[0])
    e,rd=setup('7B',ids,WORDS)
    start=time.monotonic()
    with (OUT/'read.jsonl').open('x') as f:
        for i,r in enumerate(rows):
            expired()
            d=one(e,rd,r,i==0)
            print(json.dumps(d,allow_nan=False,separators=(',',':')),file=f,flush=True)
            print(i+1,len(rows),rd.calls,round(time.monotonic()-start,2),flush=True)
    save('summary.json',dict(inputs=ids,n=len(rows),prompts=questions(),cap=CAP,words=WORDS,
        methods=METHODS,tokens=rd.ids,checks=rd.checks,calls=rd.calls,
        peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))
if __name__=='__main__':main()
