"""Fixed query and cues. Intervene on the same-image copy, never the inspected image."""
import json,time
import numpy as np
import torch
from PIL import Image
from common import expired,OUT,parent_file,read_jsonl,save,sha
from engine import tensor_hash
from multitask.panel import panel
from multitask.read import Sharded,Answer,SIDE
from normalpair.design import assign
from normalpair.pair import encode
from normalpair.render import form,pack,paired_call
from scorecard import parents,read

def place(t,l,v,grid,coord):
    s=pack(t,l,v,grid)
    slots=torch.where(t['ids'][0,s['keep']]==151655)[0].reshape(2,49)
    first,second=slots
    x=s['pos'].clone()
    x[:,:,first]=t['pos'][:,:,t['ix'][0,coord]]
    fixed=torch.ones(s['text'],device=x.device,dtype=torch.bool)
    fixed[first]=False
    assert torch.equal(x[:,:,fixed],s['pos'][:,:,fixed])
    assert torch.equal(s['bare'][0,second],v) and torch.equal(s['bare'][0,first],l)
    assert torch.equal(x[:,:,second],t['pos'][:,:,t['ix'][1,grid]])
    if not torch.equal(coord,grid):
        expected=torch.tensor([[0,1,1]],device=x.device).T
        assert torch.equal((x-s['pos'])[:,0,first],expected.expand(3,49))
    s['pos']=x
    return s

def edit(e,im,gamma,grid):
    lut=[int(255*(i/255)**gamma+0.5) for i in range(256)]
    moved=im.point(lut*3)
    p=e.prepare(moved,SIDE)
    v=p['visual']
    assert torch.isfinite(v).all()
    tiles=grid[:,None]+grid.new_tensor([0,1,14,15])
    diff=np.asarray(moved).astype(float)-np.asarray(im).astype(float)
    return v[tiles].float().mean(1).half(),dict(gamma=gamma,mae=float(abs(diff).mean()),
        maximum=int(abs(diff).max()),rgb=sha(moved.tobytes()))

def arms(e,im,p,v,g,normal,wrong):
    for name,left in [('mean',v),('tl',p['visual'][g]),('br',p['visual'][g+15])]:
        for c,coord in [('tl',g),('br',g+15)]:
            yield name+'.'+c,left,coord,{}
    for gamma in (0.8,1.25):
        l,info=edit(e,im,gamma,g)
        yield 'gamma'+str(gamma),l,g,info
    yield 'match',normal,g,{}
    yield 'wrong',wrong,g,{}

@torch.inference_mode()
def main():
    ref,_,mf,mk,lock,pair=parents()[:6]
    rows=panel(ref,'pilot')
    bad=assign(rows)
    prior=read_jsonl(parent_file(pair,'answers.jsonl'))
    e=Sharded(read(lock)['source'])
    rd=Answer(e)
    assert read(pair)['lock']==e.lock and read(pair)['tokens']==rd.ids
    start=time.monotonic()
    refs=[encode(e,r,True,d['refvis']) for r,d in zip(rows,prior,strict=True)]
    checks=[]
    with (OUT/'answers.jsonl').open('x') as f:
        for i,(r,d) in enumerate(zip(rows,prior,strict=True)):
            expired()
            assert r['id']==d['id'] and d['wrong']==rows[bad[i]]['id']
            im,p,v,g=encode(e,r,False,d['visual'])
            nim,n,normal,_=refs[i]
            ts=[form(e,p,im,n,nim,q['prompt'],'neutral',i==0) for q in r['questions']]
            old=d['arms']['neutral.copy']
            assert old['template']==[t['template'] for t in ts] and tensor_hash(v)==old['right']
            row=dict(id=d['id'],questions=d['questions'],right=old['right'],template=old['template'],arms={})
            for key,left,coords,info in arms(e,im,p,v,g,normal,refs[bad[i]][2]):
                batch=[place(t,left,v,g,coords) for t in ts]
                ans=paired_call(rd,batch)
                if key in ('mean.tl','match','wrong'):
                    orig=d['arms']['neutral.'+('copy' if key=='mean.tl' else key)]
                    assert ans==orig['answers'] and tensor_hash(left)==orig['left']
                if i==0:
                    t=batch[0]
                    direct=e.model(inputs_embeds=t['bare'],position_ids=t['pos'],attention_mask=t['mask'],
                                   use_cache=False).logits[0,-1].to(rd.head).float()
                    checks.append(dict(key=key,top=int(direct.argmax())==ans[0]['tokens'][0],
                            error=float((direct[rd.letter]-direct.new_tensor(ans[0]['scores'])).abs().max())))
                cos=torch.nn.functional.cosine_similarity(v.float(),left.float(),dim=-1)
                row['arms'][key]=dict(answers=ans,info=info,left=tensor_hash(left),cos=float(cos.mean()),
                    pos=tensor_hash(batch[0]['pos']))
            print(json.dumps(row,allow_nan=False),file=f,flush=True)
            if i%4==0:print(i+1,round(time.monotonic()-start,2),flush=True)
    assert rd.calls==240
    save('summary.json',dict(inputs=parents(),model='7B',n=24,checks=checks,lock=e.lock,calls=rd.calls,
        tokens=rd.ids,side=SIDE,arms=list(row['arms']),queries=24,normal=24,gamma=48,matched=3*119))
if __name__=='__main__':main()
