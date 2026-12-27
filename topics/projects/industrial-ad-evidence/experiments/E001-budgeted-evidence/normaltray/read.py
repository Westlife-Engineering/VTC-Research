"""OH01. Read normal fit alone. Subsequent inference must cite the frozen layouts."""
import json,sys,time
import torch
from common import OUT,expired,save,sha,parent_file
from engine import tensor_hash
from fruitqa.read import setup,templates
from locofields.data import load_rgb
from normaltray.panel import inputs
from normaltray.rule import freeze,rough
from scorecard import parents,read
from targetpoint.layout import crops,shrink,PROMPT
from targetpoint.local import encode,WORDS,CAP

def one(e,rd,r,verify,fit):
    with load_rgb(r) as im:
        tiles=list(crops(im))
    wide=[encode(e,x,112) for x in tiles]
    p=wide[0]
    assert all(torch.equal(q['ids'],p['ids']) and torch.equal(q['pos'],p['pos']) for q in wide)
    v=torch.stack([q['visual'] for q in wide])
    obj=dict(ticket=r['ticket'],sha256=r['sha256'],repairs=[q['repair'] for q in wide])
    if fit:obj['texture']=[rough(x) for x in tiles]
    # The smaller image only supplies the shorter prompt coordinates.
    short=e.inputs(tiles[0],56,PROMPT)
    for name,ctx,z in [('full16',p,v),('mean4',short,shrink(v))]:
        t,=templates(e,ctx,tiles[0],[PROMPT],True,WORDS,verify)
        assert torch.equal(t['ids'],ctx['ids'])
        if ctx is p:assert torch.equal(t['pos'],p['pos'])
        label='full' if ctx is p and p['repair'] is None else name
        idx=torch.arange(z.shape[1],device=e.device)
        ans=rd.run(ctx,[t]*15,z,idx,label,(0,) if verify else (),cap=CAP)
        obj[name]=dict(rows=z.shape[1],text=t['text'],template=t['template'],content=tensor_hash(z),answers=ans)
    return obj

@torch.inference_mode()
def main():
    mode,=sys.argv[1:]
    assert mode in ('fit','queries')
    ids=parents()
    if mode=='queries':
        assert read(ids[2])['inputs'][:2]==ids[:2] and read(ids[2])['mode']=='fit'
        assert read(ids[2])['plan']==sha(parent_file(ids[2],'plan.json').read_bytes())
    batch=inputs(ids[0],mode)
    e,rd=setup('7B',ids,WORDS)
    t=time.monotonic()
    rows=[]
    with (OUT/'answers.jsonl').open('x') as f:
        for i,r in enumerate(batch):
            expired()
            d=one(e,rd,r,i==0,mode=='fit')
            rows.append(d)
            print(json.dumps(d,allow_nan=False,separators=(',',':')),file=f,flush=True)
            print(i+1,len(batch),rd.calls,round(time.monotonic()-t,2),flush=True)
    if mode=='fit':
        save('plan.json',freeze(rows))
    plan=OUT/'plan.json' if mode=='fit' else parent_file(ids[2],'plan.json')
    save('summary.json',dict(inputs=ids,mode=mode,n=len(rows),model='7B',prompt=PROMPT,words=WORDS,
         cap=CAP,tokens=rd.ids,calls=rd.calls,checks=rd.checks,answers=sha((OUT/'answers.jsonl').read_bytes()),
         plan=sha(plan.read_bytes()),peak=[torch.cuda.max_memory_allocated(i) for i in range(2)]))
if __name__=='__main__':main()
