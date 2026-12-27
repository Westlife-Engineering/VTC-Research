"""Replay the final pre- and post-merger arms from an unmodified native forward."""
import sys,time,json
from PIL import Image
import torch
from common import OUT,expired,read_jsonl,parent_file,save
from contrast.language import Sharded
from engine import Engine,tensor_hash
from multitask.panel import panel,rgb
from multitask.vqa import Answer,template
from stageqa.stages import SIDE,tiles,average,broadcast
from scorecard import parents,read
from normqa.axes import ARMS,geometry

def endpoints(e,p):
    idx=tiles(e.device)
    before=p['blocks'][32]
    assert torch.isfinite(before).all() and torch.isfinite(p['visual']).all()
    u=broadcast(average(before,idx),idx)
    inv=e.inverse(SIDE)
    wide=u[inv.argsort()].reshape(-1,1280)
    projected=e.vi.merger(wide)[inv]
    assert torch.equal(projected[idx],projected[idx[:,0]][:,None].expand_as(projected[idx]))
    return average(p['visual'],idx),average(projected,idx),idx[:,0]

@torch.inference_mode()
def main():
    model=sys.argv[1]
    assert model in ('3B','7B')
    ids=parents()
    old=read(ids[2])
    assert old['model']==model and old['panel']==ids[0] and old['part']=='pilot'
    jobs=panel(ids[0],'pilot')
    stage=read_jsonl(parent_file(ids[2],'stage.jsonl'))
    mf=read_jsonl(parent_file(read(ids[3])['inputs'][0],'answers.jsonl'))
    e=Engine() if model=='3B' else Sharded(read(ids[1])['source'])
    rd=Answer(e)
    assert old['tokens']==rd.ids and len(jobs)==24
    tic=time.monotonic()
    n=0
    with (OUT/'records.jsonl').open('x') as f:
        for i,(r,z,q) in enumerate(zip(jobs,stage,mf,strict=True)):
            expired()
            im=rgb(r).resize((SIDE,SIDE),Image.Resampling.BICUBIC)
            p=e.prepare(im,SIDE,taps=(32,))
            assert r['id']==z['id']==q['id'] and r['sha256']==z['image']==q['image']
            assert tensor_hash(p['visual'])==q['visual']==z['arms']['full']['content']
            assert z['questions']==q['questions']==[v['id'] for v in r['questions']]
            ts=[template(e,p,im,v['prompt'],i==0) for v in r['questions']]
            assert [t['template'] for t in ts]==z['template']==q['template']
            m,b,g=endpoints(e,p)
            arms,meta=geometry(m,b)
            result=dict(id=r['id'],image=r['sha256'],questions=z['questions'],template=z['template'],meta=meta,arms={})
            for k,x in arms.items():
                answers=rd.run(p,ts,x,g,k,(0,len(ts)-1) if i==0 else ())
                out=dict(content=tensor_hash(x),selected=g.tolist(),answers=answers)
                if k in ('mean','b32'):
                    assert z['arms'][k]==out,k
                if k=='mean':assert q['arms'][k]==out
                result['arms'][k]=out
            print(json.dumps(result,allow_nan=False),file=f,flush=True)
            n+=len(ts)
            if i%4==0:print(i+1,n,round(time.monotonic()-tic,2),flush=True)
    assert n==119 and rd.calls==24*len(ARMS)
    save('summary.json',dict(inputs=ids,n=len(jobs),queries=n,model=model,arms=ARMS,side=SIDE,cap=8,
       lock=e.lock,tokens=rd.ids,calls=rd.calls,replayed=2*n,checks=rd.checks,
       peak=[torch.cuda.max_memory_allocated(j) for j in range(torch.cuda.device_count())]))
if __name__=='__main__':main()
