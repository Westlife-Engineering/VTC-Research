"""OI01. Keep untouched and transformed views separate. Never use answers to select a row."""
import time,json
from PIL import Image
import torch
from common import OUT,expired,save
from engine import tensor_hash
from fruitqa.read import setup,templates
from locofields.data import load_rgb
from multitask.precision import recover
from scorecard import parents
from wirepath.design import WORDS,QUESTIONS,VIEWS,FREE,CAP,FREE_CAP,panel,spatial

def views(im):
    yield 'native',im
    yield 'mirror',im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    w,h=im.size
    strip=Image.new('RGB',(w,h),(127,127,127))
    strip.paste(im.crop((w//3,0,w-w//3,h)),(w//3,0))
    yield 'strip',strip

def run(e,rd,r,first):
    im=load_rgb(r)
    arms={};meta={}
    qs=list(QUESTIONS.values())
    for key,u in views(im):
        p=e.prepare(u,392,taps=(16,),prompt=qs[0])
        p['repair']=recover(e,p)
        meta[key]=dict(pixels=tensor_hash(p['pixels']),repair=p['repair'])
        ts=templates(e,p,u,qs,True,WORDS,first)
        assert torch.equal(ts[0]['ids'],p['ids']) and torch.equal(ts[0]['pos'],p['pos'])
        for method in VIEWS[key]:
            name=key+'.'+method
            v,ix=spatial(p['visual'],method)
            label='full' if method=='full' and p['repair'] is None else name
            a=rd.run(p,ts,v,ix,label,tuple(range(len(ts))) if first else (),cap=CAP)
            arms[name]=dict(answers=dict(zip(QUESTIONS,a)),visual=tensor_hash(v),ix=ix.tolist(),
                     text=[t['text'] for t in ts],templates=[t['template'] for t in ts])
            if key=='native' and method in ('full','ends'):
                free=templates(e,p,u,[FREE],True,WORDS,first)
                desc,=rd.run(p,free,v,ix,label,(0,) if first else (),cap=FREE_CAP)
                arms[name]['free']=dict(answer=desc,template=free[0]['template'],text=free[0]['text'])
        if first and key=='native':
            no=templates(e,p,None,qs,False,WORDS,True)
            a=rd.run(p,no,v[:0],ix[:0],'blind',cap=CAP)
            txt=templates(e,p,None,[FREE],False,WORDS,True)
            desc,=rd.run(p,txt,v[:0],ix[:0],'blind',cap=FREE_CAP)
            save('blind.json',dict(answers=dict(zip(QUESTIONS,a)),free=dict(answer=desc)))
    return dict(ticket=r['ticket'],sha256=r['sha256'],meta=meta,arms=arms)

@torch.inference_mode()
def main():
    ids=parents()
    rows=panel(ids[0])
    e,rd=setup('7B',ids,WORDS)
    start=time.monotonic()
    with (OUT/'read.jsonl').open('x') as f:
        for i,r in enumerate(rows):
            expired()
            d=run(e,rd,r,i==0)
            print(json.dumps(d,allow_nan=False,separators=(',',':')),file=f,flush=True)
            print(i+1,len(rows),rd.calls,round(time.monotonic()-start,2),flush=True)
    save('summary.json',dict(inputs=ids,model='7B',n=len(rows),prompts=QUESTIONS,cap=CAP,words=WORDS,
        free=FREE,free_cap=FREE_CAP,tokens=rd.ids,checks=rd.checks,calls=rd.calls,
        peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))
if __name__=='__main__':main()
