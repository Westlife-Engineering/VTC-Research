"""MB05c. Lookup masks of one shared 49-row cache, and length-preserving donor controls."""
import sys,json,time
import torch
import numpy as np
from PIL import Image
from binding.panel import CS,base,rows,cells
from binding.reader import Reader
from common import sha,expired,save,OUT,parent_file,read_jsonl
from engine import Engine,tensor_hash
from contrast.language import Sharded
from rowlink.marks import draw,XY,layouts,questions
from scorecard import parents,read


def regions():
    full=layouts()["both"]
    a,b,c,d=[cells(*t) for t in XY]
    upper,lower=np.r_[a,b],np.r_[c,d]
    bg=np.setdiff1d(full,np.r_[upper,lower])
    assert len(bg)==33
    return dict(upper=upper,lower=lower,bg=bg[np.linspace(0,32,8).round().astype(int)])


@torch.inference_mode()
def main():
    model=sys.argv[1]
    run=parents()[0]
    s=read(run)
    assert model in ('3','7') and s['model']==model and s['stage']=='compress'
    rr={(d['id'],d['u'],d['v']):d for d in read_jsonl(parent_file(run,"events.jsonl"))}
    e=Engine() if model=="3" else Sharded(read(parents()[1])["source"])
    rd=Reader(e,questions())
    ix=torch.as_tensor(layouts()['both'],device=e.device)
    masks={name:torch.as_tensor(np.isin(layouts()['both'],r),device=e.device) for name,r in regions().items()}
    assert all(int(m.sum())==8 for m in masks.values())
    count=0
    tic=time.monotonic()
    end=3 if model=='3' else 2
    with (OUT/'masks.jsonl').open('x') as f:
        for r in rows(range(6),1,end):
            rgb=base(r)
            normal=rd.prepare(Image.fromarray(rgb))['visual'][ix]
            for u,v in CS:
                expired()
                ref=rr[r['id'],u,v]
                im=draw(rgb,u,v)
                assert sha(im.tobytes())==ref['rgb']
                p=rd.prepare(im)
                z=p['visual'][ix]
                assert rd.answer("both",z,ix,p)==ref['arms']['both']
                arms={}
                for name,m in masks.items():
                    for mode in ['drop','normal']:
                        tag=mode+'_'+name
                        if mode=='drop':
                            v0,i=z[~m],ix[~m]
                        else:
                            v0,i=torch.where(m[:,None],normal,z),ix
                        logits=rd.batch(v0,i)
                        if count==0 and name=='upper':
                            rd.verify(tag,p,v0,i,logits)
                        arms[tag]=dict(k=len(i),coords=tensor_hash(i),content=tensor_hash(v0),
                           pair=logits.gather(1,rd.tok).tolist(),top=logits.argmax(-1).tolist())
                print(json.dumps(dict(id=r['id'],product=r['product'],u=u,v=v,base=ref['base'],
                  rgb=ref['rgb'],arms=arms),allow_nan=False),file=f,flush=True)
                count+=1
            print(model,r['product'],count,round(time.monotonic()-tic,2),flush=True)
    assert count==24*(end-1)
    save('summary.json',dict(model=model,run=run,checks=rd.checks,end=end,n=count,
          masks={key:a.tolist() for key,a in regions().items()},peak=[int(torch.cuda.max_memory_allocated(i))
              for i in range(torch.cuda.device_count())]))


if __name__=='__main__':
    main()
