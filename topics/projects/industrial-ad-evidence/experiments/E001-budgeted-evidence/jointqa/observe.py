"""Measure the decoder's actual calls with a hook. Exclude one-time verification prefill."""
import json
import time
from PIL import Image
import torch
from common import OUT,expired,parent_file,read_jsonl,save
from contrast.language import Sharded
from engine import tensor_hash
from multitask.panel import panel,rgb
from multitask.vqa import Answer,template
from multitask.read import SIDE
from scorecard import parents,read
from jointqa.message import CAP,ORDERS,SOURCES,prompts,work

class Probe(Answer):
    def __init__(self,e):
        super().__init__(e)
        self.trace=[]
        self.paused=False
        def capture(module,args,kwargs):
            if not self.paused:
                x=kwargs.get('inputs_embeds')
                if x is None:x=kwargs['input_ids']
                self.trace.append(list(x.shape[:2]))
        self.hook=e.lm.register_forward_pre_hook(capture,with_kwargs=True)

    def check(self,*args):
        self.paused=True
        try:
            super().check(*args)
        finally:
            self.paused=False

@torch.inference_mode()
def main():
    ids=parents()
    ref=read(ids[2])
    assert ref['input']==ids[:2] and ref['model']=='7B' and ref['part']=='pilot' and ref['side']==SIDE
    jobs=panel(ids[0],'pilot')
    old=read_jsonl(parent_file(ids[2],'answers.jsonl'))
    assert len(jobs)==len(old)==24
    e=Sharded(read(ids[1])['source'])
    rd=Probe(e)
    assert rd.ids==ref['tokens']
    pos=torch.arange(196,device=e.device)
    tiles=pos.view(7,2,7,2).transpose(1,2).reshape(49,4)
    gray=Image.new('RGB',(SIDE,SIDE),(128,)*3)
    constant=e.prepare(gray,SIDE,taps=(16,))
    qcount=0
    tic=time.monotonic()
    with (OUT/'records.jsonl').open('x') as f:
        for i,(r,m) in enumerate(zip(jobs,old,strict=True)):
            expired()
            assert m['id']==r['id'] and m['image']==r['sha256']
            assert m['questions']==[x['id'] for x in r['questions']]
            im=rgb(r).resize((SIDE,SIDE),Image.Resampling.BICUBIC)
            p=e.prepare(im,SIDE,taps=(16,))
            assert tensor_hash(p['visual'])==m['visual']
            bodies=[q['prompt'] for q in r['questions']]
            data=dict(id=r['id'],questions=m['questions'],image=m['image'],arms={},templates={})
            for origin in SOURCES:
                image,rep=(im,p) if origin=='real' else (gray,constant)
                v=rep['visual']
                assert v.shape==(196,e.width) and torch.isfinite(v).all()
                states={'full':(v,pos),'mean':(v[tiles].float().mean(1).half(),tiles[:,0])}
                for mode in ORDERS:
                    ts=[template(e,rep,image,s,i==0) for s in prompts(bodies,mode)]
                    row=dict(text=[t['text'] for t in ts],hashes=[t['template'] for t in ts])
                    if mode=='single':
                        assert row==dict(text=m['text'],hashes=m['template'])
                    if origin=='real':
                        data['templates'][mode]=row
                    else:
                        assert data['templates'][mode]==row
                    for name,(x,g) in states.items():
                        prefix='.'.join([origin,mode,name])
                        j=len(rd.trace)
                        checks=tuple(sorted({0,len(ts)-1})) if i==0 and origin=='real' else ()
                        answers=rd.run(rep,ts,x,g,name,checks,cap=CAP[mode])
                        arm=dict(content=tensor_hash(x),selected=g.tolist(),answers=answers)
                        if mode=='single' and origin=='real':
                            assert arm==m['arms'][name]
                        cost=work(row['text'],len(g),answers)
                        shapes=rd.trace[j:]
                        assert shapes==[[len(ts),max(row['text'])+len(g)]]+[[len(ts),1]]*cost['decode_calls']
                        data['arms'][prefix]=dict(**arm,cost=cost,shapes=shapes)
            print(json.dumps(data,allow_nan=False,separators=(',',':')),file=f,flush=True)
            qcount+=len(bodies)
            print(i+1,qcount,round(time.monotonic()-tic,3),flush=True)
    rd.hook.remove()
    assert rd.calls==24*12 and qcount==119
    save('summary.json',dict(inputs=ids,n=len(jobs),questions=qcount,tokens=rd.ids,checks=rd.checks,
        calls=rd.calls,lm_calls=len(rd.trace),model='7B',side=SIDE,cap=CAP,lock=e.lock,
        peak=[torch.cuda.max_memory_allocated(k) for k in range(2)]))

if __name__=='__main__':
    main()
