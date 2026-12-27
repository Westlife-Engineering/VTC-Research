"""MH02. Factor physical flip, causal token order and mRoPE. Check every row in the 14x14 grid."""
from itertools import product
import json,time,sys
import torch
from PIL import Image
from common import OUT,expired,save,sha
from engine import Engine,tensor_hash
from multitask.panel import panel,rgb
from multitask.release import TASKS
from mirrorqa.matched import Matched as Answer
from scorecard import parents
from mirrorqa.read import eligible,encode,FLIPS,prompts
from mirrorqa.score import outputs

def axes(e,axis,n=14):
    identity=torch.arange(n*n,device=e.device)
    flip=identity.view(n,n).flip(1 if axis=='X' else 0).flatten()
    assert torch.equal(flip[flip],identity)
    return identity,flip

def cross(p,ts,a,b,c,perm):
    # a,b,c are E,S,L. Original site j goes to perm[a][j] in the vision grid.
    # Read the content for token t from the physical grid, and assign its mRoPE coordinates.
    take=perm[a^b]; coords=perm[b^c]; slot=perm[b]
    assert torch.equal(take[slot],perm[a]) and torch.equal(coords[slot],perm[c])
    dense=p['visual']
    q=torch.arange(196,device=dense.device)
    base=q
    if len(take)==49:
        # Source panels are 14x14. Preserve MF's exact top-left representatives.
        u=q.reshape(7,2,7,2).transpose(1,2).reshape(49,4)
        base=u[:,0]
        dense=dense[u].float().mean(1).half()
        assert torch.equal(base,2*(perm[0]//7)*14+2*(perm[0]%7))
    v=dense[take]
    coords=base[coords]
    assert torch.equal(v[slot],dense[perm[a]])
    pre=ts[0]['prefix']
    ref=ts[0]['pos'][:,0]
    ideal=ref[:,pre:pre+196]
    actual=ideal[:,coords]
    assert torch.equal(actual[:,slot],ideal[:,base[perm[c]]])
    assert (ideal[0]==ideal[0,0]).all()
    assert torch.equal(ideal[1]-ideal[1,0],q//14)
    assert torch.equal(ideal[2]-ideal[2,0],q%14)
    return v,coords

@torch.inference_mode()
def main():
    par=parents()
    size=int(sys.argv[1]) if len(sys.argv)>1 else 196
    assert size in (49,196)
    old=outputs(par[4]); use=eligible()
    rows=panel(par[0])
    e=Engine(); reader=Answer(e)
    start=time.monotonic(); checked=0
    with (OUT/'cross.jsonl').open('x') as f:
        for i,directions in use.items():
            expired()
            row=rows[i]; q,=[t for t in row['questions'] if t['task']==TASKS[2]]
            for ref in (False,True):
                base=rgb(row,ref).resize((392,392),Image.Resampling.BICUBIC)
                inputs={}
                for name in ['I',*directions]:
                    im=base if name=='I' else base.transpose(FLIPS[name])
                    p,ts=encode(e,im,prompts(q),False)
                    original=old[i,ref,name]
                    assert original['text']==[t['template'] for t in ts]
                    assert original['visual']==tensor_hash(p['visual']) and original['pixels']==sha(im.tobytes())
                    assert original['coordinates']==tensor_hash(ts[0]['pos'])
                    inputs[name]=(p,ts)
                for axis in directions:
                    print(i,ref,axis,reader.calls,round(time.monotonic()-start,2),flush=True)
                    perm=axes(e,axis,7 if size==49 else 14)
                    for a,b,c in product(range(2),repeat=3):
                        orientation=axis if a else 'I'
                        p,ts=inputs[orientation]
                        x,ix=cross(p,ts,a,b,c,perm)
                        anchor=a==b==c
                        check=(0,) if (not ref and i==next(iter(use))) else ()
                        ans=reader.run(p,ts,x,ix,'full' if anchor and size==196 else 'cross',check)
                        if anchor:
                            if size==196:
                                assert ans==old[i,ref,orientation]['answers']
                            else:
                                from multitask.read import selectors
                                _,tiles,grid,_,_=selectors(x.new_zeros(196))
                                assert torch.equal(grid,ix)
                                assert torch.equal(p['visual'][tiles].float().mean(1).half(),x)
                            checked+=1
                        print(json.dumps(dict(index=i,reference=ref,axis=axis,E=a,S=b,L=c,P=a,C=a^b,R=b^c,
                               answers=ans,content=tensor_hash(x),coords=tensor_hash(ix)),allow_nan=False),
                               file=f,flush=True)
    assert reader.calls==400 and checked==100
    save('summary.json',dict(inputs=par,size=size,n=19,axes=25,calls=reader.calls,checked=checked,
         checks=reader.checks,keys=reader.ids,seconds=time.monotonic()-start))
if __name__=='__main__':main()
