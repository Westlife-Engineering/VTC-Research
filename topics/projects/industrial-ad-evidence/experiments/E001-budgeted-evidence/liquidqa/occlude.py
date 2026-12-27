"""NP01. Predefined equal-area gray rectangles on matched pairs. Restore unedited images exactly."""
import json,time
import torch
from common import OUT,save,parent_file,read_jsonl,expired
from engine import tensor_hash
from fruitqa.read import setup,templates,infer
from locofields.data import load_rgb
from liquidqa.panel import load
from liquidqa.protocol import formats,WORDS,PROMPTS
from multitask.precision import recover
from scorecard import parents,read

REGIONS=dict(base=None,neck=(240,112,560,496),sticker=(240,672,560,1056))
AXES=('horizontal','vertical')

def transform(im,k):
    img=im.copy()
    if k!='base':
        assert im.size==(800,1600)
        img.paste((128,128,128),REGIONS[k])
    return img

def subset(score):
    p=read_jsonl(parent_file(score,'pairs.jsonl'))
    ij,=[r['pairs'] for r in p if r['name']=='near']
    keep={i for pair in ij for i in pair}
    assert len(keep)==24
    return sorted(keep)

@torch.inference_mode()
def main():
    ids=parents()
    panel,_,src,score=ids[:4]
    rows=load(panel)
    assert read(score)['inputs'][:2]==[panel,src]
    keep=subset(score)
    old=read_jsonl(parent_file(src,'read.jsonl'))
    e,rd=setup('7B',ids,WORDS)
    assert rd.ids==read(src)['tokens']
    begin=time.monotonic()
    with (OUT/'read.jsonl').open('x') as f:
        for i in keep:
            expired()
            r=rows[i]
            assert r['ticket']==old[i]['ticket']
            im=load_rgb(r)
            for zone in REGIONS:
                img=transform(im,zone)
                p=e.prepare(img,392,taps=(16,),prompt=PROMPTS['high'])
                p['repair']=recover(e,p)
                ts=templates(e,p,img,list(PROMPTS.values()),True,WORDS,i==keep[0])
                raw=p['visual']
                meta=dict(repair=p['repair'],native=tensor_hash(raw),pixels=tensor_hash(p['pixels']))
                out={}
                for method,v,ix in formats(raw):
                    if method not in AXES:continue
                    out[method]=infer(rd,p,ts,v,ix,method,i==keep[0])
                    a=old[i]['arms'][method]
                    assert out[method]['templates']==a['templates'] and out[method]['selected']==a['selected']
                    if zone=='base':assert meta==old[i]['meta'] and out[method]==a
                    else:assert meta['pixels']!=old[i]['meta']['pixels']
                print(json.dumps(dict(ticket=r['ticket'],meta=meta,arms=out,zone=zone),allow_nan=False),file=f,flush=True)
            print('completed',i,rd.calls,round(time.monotonic()-begin,2),flush=True)
    save('summary.json',dict(inputs=ids,n=len(keep),calls=rd.calls,methods=AXES,regions=REGIONS,
                prompts=PROMPTS,words=WORDS,tokens=rd.ids,checks=rd.checks))
if __name__=='__main__':main()
