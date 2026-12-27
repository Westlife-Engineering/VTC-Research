"""MO01. Regress MF01/MK02, then change only the additional image and cue."""
import json,time
import torch
from PIL import Image
from common import expired,OUT,parent_file,read_jsonl,save
from engine import tensor_hash
from multitask.panel import panel,rgb
from multitask.read import Sharded,template,selectors,Answer,recover,SIDE
from normalpair.design import CONTENTS,CUES,labels,assign
from normalpair.render import form,pack,check,paired_call
from revisitqa.anchor import paired
from scorecard import parents,read

def encode(e,r,normal,expected):
    im=rgb(r,normal).resize((SIDE,SIDE),Image.Resampling.BICUBIC)
    p=e.prepare(im,SIDE,taps=(16,))
    assert not recover(e,p) and tensor_hash(p['visual'])==expected
    _,tiles,grid,_,_=selectors(p['visual'].new_zeros(196))
    return im,p,p['visual'][tiles].float().mean(1).half(),grid

@torch.inference_mode()
def main():
    panelid,manifest,old,anchor,weights=parents()[:5]
    rows=panel(panelid,'pilot')
    wrong=assign(rows)
    prior=read_jsonl(parent_file(old,'answers.jsonl'))
    mk={z['id']:z for z in read_jsonl(parent_file(anchor,'answers.jsonl'))}
    assert len(rows)==len(prior)==24 and len(mk)==144
    e=Sharded(read(weights)['source'])
    rd=Answer(e)
    assert read(old)['lock']==read(anchor)['lock']==e.lock
    assert read(old)['tokens']==read(anchor)['tokens']==rd.ids
    words={k:len(e.tokenizer.encode(v,add_special_tokens=False)) for k,v in labels.items()}
    print('label lengths',words,flush=True)
    assert len(set(words.values()))==1
    start=time.monotonic()
    checks=[]
    refs=[encode(e,r,True,z['refvis']) for r,z in zip(rows,prior)]
    questions=0
    with (OUT/'answers.jsonl').open('x') as f:
        for i,(r,z) in enumerate(zip(rows,prior,strict=True)):
            expired()
            uid=r['id']
            assert uid==z['id']
            m=mk[uid]
            qs=r['questions']
            assert m['questions']==z['questions']==[q['id'] for q in qs]
            im,p,v,grid=encode(e,r,False,z['visual'])
            views=dict(match=refs[i],wrong=refs[wrong[i]],copy=(im,p,v,grid))
            ts=[template(e,p,im,q['prompt'],not i) for q in qs]
            assert [t['template'] for t in ts]==z['template']==m['template']
            data=dict(id=uid,questions=z['questions'],visual=z['visual'],refvis=z['refvis'],
               wrong=rows[wrong[i]]['id'],arms={})
            name,v2,g2=next(paired(p['visual'],v.new_zeros(196)))
            assert name=='mean2'
            for method,hidden,cols,target in [('mean',v,grid,z),('mean2',v2,g2,m)]:
                d=target['arms'][method]
                assert d['content']==tensor_hash(hidden) and cols.tolist()==d['selected']
                ans=rd.run(p,ts,hidden,cols,method,(0,) if not i else ())
                assert ans==d['answers']
                data['arms'][method]=dict(text=z['text'],answers=ans,rows=len(cols))
            base=None
            for cue in CUES:
                nim,n,_,_=refs[i]
                two=[form(e,p,im,n,nim,q['prompt'],cue,not i) for q in qs]
                if base is None:
                    base=two
                else:
                    for a,b in zip(base,two,strict=True):
                        assert torch.equal(a['pos'],b['pos']) and torch.equal(a['ix'],b['ix'])
                for content in CONTENTS:
                    key=cue+'.'+content
                    alt,left,lv,g=views[content]
                    assert torch.equal(grid,g)
                    inputs=[pack(t,lv,v,grid) for t in two]
                    ans=paired_call(rd,inputs)
                    if not i:
                        t=form(e,p,im,left,alt,qs[0]['prompt'],cue,True)
                        assert torch.equal(t['ids'],two[0]['ids'])
                        checks.append(dict(arm=key,**check(e,rd,left,p,t,lv,v,grid,ans[0],key=='compare.match')))
                    data['arms'][key]=dict(text=[t['text'] for t in two],answers=ans,rows=98,
                        template=[t['template'] for t in two],left=tensor_hash(lv),right=tensor_hash(v))
            print(json.dumps(data,allow_nan=False),file=f,flush=True)
            questions+=len(qs)
            print(i+1,questions,round(time.monotonic()-start,2),flush=True)
    assert questions==119 and rd.calls==24*14+1
    save('summary.json',dict(inputs=parents(),model='7B',side=SIDE,n=len(rows),questions=questions,
           lock=e.lock,calls=rd.calls,tokens=rd.ids,checks=checks,single=rd.checks,labels=labels,words=words,
           queries=24,normal=24,native='separate diagnostic, first item',pilot=True,
           peak=[torch.cuda.max_memory_allocated(k) for k in range(2)]))
if __name__=='__main__':main()
