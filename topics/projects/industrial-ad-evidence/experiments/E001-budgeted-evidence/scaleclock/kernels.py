"""Post-timing process. Identify SDPA backend names, never record any timing as evidence."""
import torch
from torch.profiler import profile,ProfilerActivity
from common import expired,save,parent_file,read_jsonl
from engine import Engine
from multitask.panel import panel,rgb
from scorecard import parents,read
from scaleclock.service import MODES,choose,request,PLAN,lock_plan
from scaleclock.wall import freeze

@torch.inference_mode()
def main():
    ids=parents()
    lock_plan()
    freeze(ids[2])
    quality=read(ids[2])
    wall=read(ids[3])
    assert wall['inputs'][:3]==ids[:3] and wall['plan']==quality['plan']==PLAN
    expected={(v['i'],v['arm'],v['mode']):v for v in read_jsonl(parent_file(ids[2],'answers.jsonl'))}
    jobs=panel(ids[0],'pilot')
    samples=[0,next(i for i,r in enumerate(jobs) if len(r['questions'])==4)]
    e=Engine()
    items=[]
    for i in samples:
        r=jobs[i]
        im=rgb(r)
        for mode in MODES:
            if mode=='ad' and i!=0:continue
            words=[x['prompt'] for x in choose(r['questions'],mode)]
            for a in quality['arms']:
                expired()
                with profile(activities=[ProfilerActivity.CPU]) as pr:
                    result=request(e,im,a,words)
                    torch.cuda.synchronize()
                assert result==expected[i,a,mode]['output']
                counts={item.key:item.count for item in pr.key_averages()
                        if 'scaled_dot_product' in item.key or 'efficient_attention' in item.key}
                assert counts['aten::scaled_dot_product_attention']==32+36*result['calls']
                items.append(dict(arm=a,mode=mode,i=i,b=len(words),calls=result['calls'],ops=counts))
                print(a,mode,len(words),counts,flush=True)
                del pr
    save('summary.json',dict(inputs=ids,n=len(items),observations=items,plan=PLAN))

if __name__=='__main__':main()
