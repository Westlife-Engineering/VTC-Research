"""PN01. Pair independent prompts from two items of the same product."""
import json
import time
import sys

import torch
from PIL import Image

from attentionqa.mass import representation
from common import OUT,expired,save,read_jsonl,parent_file
from engine import tensor_hash
from fruitqa.read import setup,templates
from multitask.panel import rgb
from multitask.precision import recover
from priordraft.design import KEYS,CAP,ARMS,WORDS,prompts
from priordraft.panel import jobs
from scorecard import parents,read
from unprompted.continue_read import extend


@torch.inference_mode()
def main():
    ids=parents()
    rows=jobs(ids[0])
    assert sys.argv[1:] in ([],['prefix'])
    prefix='Yes.' if len(sys.argv)>1 else ''
    if prefix:
        assert read(ids[2])['inputs']==ids[:2]
        old=read_jsonl(parent_file(ids[2],'responses.jsonl'))
        assert [r['sha256'] for r in rows]==[r['sha256'] for r in old]
    e,rd=setup('7B',ids,WORDS)
    begin=time.monotonic()
    audit=[]
    with (OUT/'responses.jsonl').open('x') as f:
        for start in range(0,len(rows),2):
            expired()
            group=rows[start:start+2]
            c=group[0]['category']
            assert len(group)==2 and all(r['category']==c for r in group)
            text=list(prompts(c).values())
            batch=[]
            records=[]
            for j,r in enumerate(group):
                im=rgb(r).resize((392,392),Image.Resampling.BICUBIC)
                p=e.prepare(im,392,taps=(16,),prompt=text[0])
                repair=recover(e,p)
                batch.append(p)
                if not j:
                    ts=templates(e,p,im,text,True,WORDS,start%8==0)
                    assert all(torch.equal(t['pos'],p['pos']) for t in ts)
                    assert all((ts[i]['ids']!=ts[k]['ids']).sum()==1 for i,k in ((0,1),(1,2),(2,3),(3,4)))
                assert torch.equal(ts[0]['ids'],p['ids'])
                records.append(dict(sha256=r['sha256'],category=c,repair=repair,
                                    templates=[t['template'] for t in ts],arms={}))
            if prefix:
                assert all(old[start+j]['templates']==o['templates'] for j,o in enumerate(records))
                ts=[extend(e,batch[0],q,prefix,True)[0] for q in text]
                for item in records:
                    item['templates']=[t['template'] for t in ts]
            for arm in ARMS:
                tensors=[]
                for item,p in zip(records,batch,strict=True):
                    v,ix=representation(p['visual'],arm)
                    item['arms'][arm]=dict(content=tensor_hash(v),selected=ix.tolist())
                    tensors.extend([v]*len(ts))
                if prefix:
                    for j,item in enumerate(records):
                        for key in ('content','selected'):
                            assert item['arms'][arm][key]==old[start+j]['arms'][arm][key]
                name='recovered' if arm=='full' and records[0]['repair'] else arm
                ans=rd.run(batch[0],ts*2,torch.stack(tensors),ix,name,(0,2,4) if not start else (),cap=CAP-(2 if prefix else 0))
                for j,item in enumerate(records):
                    item['arms'][arm]['answers']=dict(zip(KEYS,ans[j*5:j*5+5],strict=True))
                if not start and name=='full':
                    t=ts[0]
                    s=e.model.generate(input_ids=t['ids'],attention_mask=t['mask'],pixel_values=batch[0]['pixels'],
                         image_grid_thw=batch[0]['grid'],max_new_tokens=CAP-(2 if prefix else 0),repetition_penalty=1.,do_sample=False,use_cache=True)
                    seq=s[0,t['ids'].shape[1]:].tolist()
                    audit.append(dict(tokens=seq,same=seq==ans[0]['tokens']))
            for item in records:
                print(json.dumps(item,separators=(',',':'),allow_nan=False),file=f,flush=True)
            print(start+2,len(rows),rd.calls,round(time.monotonic()-begin,2))
    save('summary.json',dict(inputs=ids,model='7B',lock=e.lock,mapping=e.mapping,n=len(rows),calls=rd.calls,
         batch=10,prefix=prefix,checks=rd.checks,native=audit,cap=CAP-(2 if prefix else 0),tokens=rd.ids,side=392,
         peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))


if __name__=='__main__':
    main()
