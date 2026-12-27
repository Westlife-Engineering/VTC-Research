"""RJ01. No labels in the image prompts. Text records cover the entire product space."""
import json
import torch
from attentionqa.mass import representation
from common import OUT, expired, save, sha
from engine import tensor_hash
from fruitqa.read import setup, templates
from locofields.data import load_rgb, SAFE
from multitask.precision import recover
from scorecard import parents
from juicerule.review import panel
from juicerule.design import ARMS, CAP, CASES, WORDS, questions, record

def visual(v, arm):
    if arm=='center':
        ix=torch.arange(196,device=v.device).view(14,14)[4:11,3:10].flatten()
        return v[ix],ix
    return representation(v,arm)

def ask(reader,p,ts,v,ix,label,first,prompts):
    results=[]
    for start in range(0,len(ts),6):
        batch=ts[start:start+6]
        check=(0,2,3) if first and start==0 else ()
        results+=reader.run(p,batch,v,ix,label,check,cap=CAP)
    return dict(answers=dict(zip(prompts,results,strict=True)),ix=ix.tolist(),content=tensor_hash(v),
                templates=[t['template'] for t in ts],text=[t['text'] for t in ts])

@torch.inference_mode()
def main(methods=ARMS,words=WORDS,make_questions=questions):
    ids=parents()
    rows=panel(ids[0],'bottles')
    assert len(rows)==18 and all(set(r)==set(SAFE) and r['category']=='juice_bottle' for r in rows)
    e,rd=setup('7B',ids,words)
    prompts=make_questions()
    qs=list(prompts.values())
    path=OUT/'read.jsonl'
    with path.open('x') as log:
        for i,r in enumerate(rows):
            expired()
            with load_rgb(r) as im:
                p=e.prepare(im,392,taps=(16,),prompt=qs[0])
                p['repair']=recover(e,p)
                ts=templates(e,p,im,qs,True,words,i==0)
                assert torch.equal(ts[0]['pos'],p['pos']) and p['n']==196
            arms={}
            for arm in methods:
                v,ix=visual(p['visual'],arm)
                label='custom' if p['repair'] and arm=='full' else arm
                arms[arm]=ask(rd,p,ts,v,ix,label,i==0,prompts)
            print(json.dumps(dict(**r,arms=arms,pixels=tensor_hash(p['pixels']),repair=p['repair']),
                             allow_nan=False),file=log,flush=True)
            print(i+1,len(rows),rd.calls,flush=True)
    texts={}
    for case in ('blind',)+CASES:
        expired()
        prefix='' if case=='blind' else record(case)
        ts=templates(e,p,None,[prefix+q for q in qs],False,words,True)
        texts[case]=ask(rd,p,ts,v[:0],ix[:0],case,False,prompts)
    save('records.json',texts)
    save('summary.json',dict(inputs=ids,n=len(rows),prompts=prompts,words=words,checks=rd.checks,
        cap=CAP,calls=rd.calls,tokens=rd.ids,mapping=e.mapping,photos=sha(path.read_bytes()),
        records=sha((OUT/'records.json').read_bytes()),peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))
if __name__=='__main__':
    main()
