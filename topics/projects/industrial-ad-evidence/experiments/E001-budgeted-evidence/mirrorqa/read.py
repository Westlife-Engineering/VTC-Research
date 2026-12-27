"""MH01. Pixel reflection with native 392² MMAD prompts, label-free after the static panel restriction."""
from collections import defaultdict
import csv,json,time
from PIL import Image
import torch
from common import OUT,expired,parent_file,save,sha
from engine import Engine,tensor_hash
from multitask.panel import panel,rgb
from multitask.release import TASKS
from multitask.vqa import Answer,template
from scorecard import parents,read

FLIPS={'X':Image.Transpose.FLIP_LEFT_RIGHT,'Y':Image.Transpose.FLIP_TOP_BOTTOM}

def eligible():
    par=parents()
    use=defaultdict(list)
    with parent_file(par[3],'candidates.csv').open() as f:
        for r in csv.DictReader(f):
            if int(r['primary']) and r['axis'] in FLIPS:
                use[int(r['index'])].append(r['axis'])
    assert sorted(use)==read(par[3])['indices'] and len(use)==19 and sum(map(len,use.values()))==25
    return use

def prompts(q):
    options=q['options']
    assert len(options)==4
    first=q['prompt'].split('\n',1)[0]
    out=[first+'\n'+''.join(f'{k}. {options[(i+j)%4]}\n' for i,k in enumerate('ABCD')) for j in range(4)]
    assert out[0]==q['prompt']
    return out

def encode(e,im,qs,smoke):
    p=e.prepare(im,392)
    assert torch.isfinite(p['visual']).all()
    ts=[template(e,p,im,q,smoke) for q in qs]
    assert all(torch.equal(t['pos'],ts[0]['pos']) for t in ts)
    return p,ts

@torch.inference_mode()
def main():
    par=parents()
    use=eligible()
    rows=panel(par[0])
    e=Engine(); reader=Answer(e)
    idx=torch.arange(196,device=e.device)
    start=time.monotonic()
    with (OUT/'outputs.jsonl').open('x') as f:
        for i,axes in use.items():
            expired()
            r=rows[i]
            q,=[v for v in r['questions'] if v['task']==TASKS[2]]
            qs=prompts(q)
            for ref in (False,True):
                base=rgb(r,ref).resize((392,392),Image.Resampling.BICUBIC)
                for axis in ['I',*axes]:
                    im=base if axis=='I' else base.transpose(FLIPS[axis])
                    if axis!='I': assert im.transpose(FLIPS[axis]).tobytes()==base.tobytes()
                    print(i,ref,axis,round(time.monotonic()-start,2),flush=True)
                    smoke=i==next(iter(use))
                    p,ts=encode(e,im,qs,smoke)
                    y=reader.run(p,ts,p['visual'],idx,'full',(0,) if smoke else ())
                    print(json.dumps(dict(index=i,reference=ref,axis=axis,pixels=sha(im.tobytes()),
                             visual=tensor_hash(p['visual']),answers=y,coordinates=tensor_hash(ts[0]['pos']),
                             text=[u['template'] for u in ts],n=ts[0]['text']+196),
                             allow_nan=False),file=f,flush=True)
    assert reader.calls==88
    save('summary.json',dict(inputs=par,n=19,axes=25,calls=reader.calls,questions=reader.calls*4,
         checks=reader.checks,keys=reader.ids,seconds=time.monotonic()-start))
if __name__=='__main__':main()
