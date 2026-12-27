"""NV01. Independently answer each target and report format in a batch."""
import time,json
import torch
from attentionqa.mass import representation
from attentionqa.decode import access
from common import parent_file,OUT,expired,save
from engine import tensor_hash
from fruitqa.read import templates,setup
from locofields.data import load_rgb
from multitask.precision import recover
from scorecard import parents
from targetpoint.cells import load_panel
from targetpoint.ask import questions,CAP,METHODS

WORDS=tuple('0123456789')
def batch(e,rd,p,img,first):
    ts=templates(e,p,img,list(questions().values()),True,WORDS,first)
    pre,={v['prefix'] for v in ts}
    out={}
    for arm in METHODS:
        v,ix=representation(p['visual'],arm)
        if arm=='both':
            with access(e,arm,pre,len(ix)) as calls:
                answers=rd.run(p,ts,v,ix,arm,cap=CAP)
            assert len(calls)==max(len(a['tokens']) for a in answers)
        else:
            answers=rd.run(p,ts,v,ix,arm,range(len(ts)) if first else (),cap=CAP)
        out[arm]=dict(selected=ix.tolist(),content=tensor_hash(v),answers=answers)
    if first:
        nt=templates(e,p,None,list(questions().values()),False,WORDS,True)
        blind=rd.run(p,nt,v[:0],ix[:0],'blind',cap=CAP)
        save('blind.json',dict(answers=blind,templates=[t['template'] for t in nt]))
    return out,[t['template'] for t in ts]

@torch.inference_mode()
def main():
    ids=parents()
    rows=load_panel(ids[0])
    e,rd=setup('7B',ids,WORDS)
    begin=time.monotonic()
    with (OUT/'read.jsonl').open('x') as f:
        for i,r in enumerate(rows):
            expired()
            im=load_rgb(r)
            p=e.prepare(im,392,taps=(16,),prompt=questions()['box_double'])
            p['repair']=recover(e,p)
            out,tp=batch(e,rd,p,im,i==0)
            for k in ('content','selected'):assert out['both'][k]==out['mean'][k]
            row=dict(ticket=r['ticket'],sha256=r['sha256'],pixels=tensor_hash(p['pixels']),repair=p['repair'],templates=tp,arms=out)
            print(json.dumps(row,allow_nan=False,separators=(',',':')),file=f,flush=True)
            print(i+1,len(rows),rd.calls,round(time.monotonic()-begin,2),flush=True)
    save('summary.json',dict(inputs=ids,model='7B',n=len(rows),calls=rd.calls,words=WORDS,tokens=rd.ids,
           prompts=questions(),keys=list(questions()),methods=METHODS,cap=CAP,checks=rd.checks,
           peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))
if __name__=='__main__':main()
