"""NJ01. Reproduce the original MF01z guard over each pilot image at each input size."""
import json
from PIL import Image
import torch
from engine import Engine
from common import OUT,expired,save
from multitask.panel import panel,rgb
from multitask.precision import recover
from scorecard import parents
from scaleclock.service import CONFIGS,PLAN,lock_plan
@torch.inference_mode()
def main():
    lock_plan()
    ids=parents()
    e=Engine()
    jobs=panel(ids[0],'pilot')
    count=0
    with (OUT/'trace.jsonl').open('x') as f:
        for i,r in enumerate(jobs):
            image=rgb(r)
            for side in (196,392,784):
                expired()
                p=e.prepare(image.resize((side,side),Image.Resampling.BICUBIC),side,taps=(16,))
                v=p['visual']
                nbad=int((~torch.isfinite(v)).sum())
                print(i,side,list(v.shape),nbad,flush=True)
                repair=recover(e,p)
                if repair:count+=1
                print(json.dumps(dict(i=i,id=r['id'],side=side,bad=nbad,repair=repair),allow_nan=False),file=f,flush=True)
    save('summary.json',dict(inputs=ids,n=len(jobs),count=count,plan=PLAN))
if __name__=='__main__':main()
