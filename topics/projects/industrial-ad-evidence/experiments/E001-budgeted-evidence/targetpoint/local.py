"""NV02. Count local rows as independent images; keep full-grid anchor control."""
import json,time
import torch
from common import OUT,expired,save,parent_file,read_jsonl
from engine import tensor_hash
from fruitqa.read import setup,templates
from locofields.data import load_rgb
from multitask.precision import recover
from scorecard import parents
from targetpoint.cells import load_panel
from targetpoint.layout import crops,pool,shrink,PROMPT,ARMS

WORDS=tuple('0123456789')
CAP=8

def encode(e,im,side):
    p=e.prepare(im,side,taps=(16,),prompt=PROMPT)
    p['repair']=recover(e,p)
    return p

def run_one(e,rd,r,old,first):
    im=load_rgb(r)
    scene=encode(e,im,392)
    assert old['pixels']==tensor_hash(scene['pixels']) and old['arms']['full']['content']==tensor_hash(scene['visual'])
    assert r['ticket']==old['ticket']
    four,one,ix=pool(scene['visual'])
    tiles=list(crops(im))
    local=[encode(e,u,56) for u in tiles]
    wide=[encode(e,u,112) for u in tiles]
    v4=torch.stack([p['visual'] for p in local])
    v16=torch.stack([p['visual'] for p in wide])
    v1=v4.float().mean(1,keepdim=True).half()
    prepared={392:(scene,im),56:(local[0],tiles[0]),112:(wide[0],tiles[0])}
    ts={}
    for side,(p,img) in prepared.items():
        t,=templates(e,p,img,[PROMPT],True,WORDS,first)
        assert torch.equal(t['ids'],p['ids']) and torch.equal(t['pos'],p['pos'])
        ts[side]=t
    for batch in (local,wide):
        assert all(torch.equal(p['ids'],batch[0]['ids']) and torch.equal(p['pos'],batch[0]['pos']) for p in batch)
    out={}
    for k,v,side in [('scene4_global',four,392),('scene4',four,56),('scene1',one,56),('tile4',v4,56),
                     ('tile1',v1,56),('tile16',v16,112),('tile16to4',shrink(v16),56)]:
        ids=ix if k=='scene4_global' else torch.arange(v.shape[1],device=v.device)
        t=ts[side]
        p=prepared[side][0]
        label='full' if k in ('tile4','tile16') and p['repair'] is None else k
        checks=(0,) if first else ()
        a=rd.run(p,[t]*15,v,ids,label,checks,cap=CAP)
        out[k]=dict(rows=v.shape[1],side=side,selected=ids.tolist(),text=t['text'],
                    template=t['template'],content=tensor_hash(v),answers=a)
    assert out['scene4_global']['content']==out['scene4']['content']
    if first:
        nt,=templates(e,scene,None,[PROMPT],False,WORDS,True)
        a=rd.run(scene,[nt],four[0,:0],ix[0,:0],'blind',cap=CAP)
        save('blind.json',dict(answers=a,text=nt['text'],template=nt['template']))
    return dict(ticket=r['ticket'],sha256=r['sha256'],repairs=[p['repair'] for p in [scene,*local,*wide]],arms=out)

@torch.inference_mode()
def main():
    ids=parents()
    rows=load_panel(ids[0])
    old=read_jsonl(parent_file(ids[2],'read.jsonl'))
    e,rd=setup('7B',ids,WORDS)
    begin=time.monotonic()
    with (OUT/'local.jsonl').open('x') as f:
        for i,(r,b) in enumerate(zip(rows,old,strict=True)):
            expired()
            d=run_one(e,rd,r,b,i==0)
            print(json.dumps(d,allow_nan=False,separators=(',',':')),file=f,flush=True)
            print(i+1,len(rows),rd.calls,round(time.monotonic()-begin,2),flush=True)
    save('summary.json',dict(inputs=ids,model='7B',n=len(rows),prompt=PROMPT,cap=CAP,words=WORDS,
              tokens=rd.ids,calls=rd.calls,checks=rd.checks,methods=ARMS,
              peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))
if __name__=='__main__':main()
