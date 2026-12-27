"""OI01a. Same isolated B=1 greedy rollouts, only extend the output budget."""
import json,time
import torch
from common import OUT,save,expired,parent_file,read_jsonl
from engine import tensor_hash
from fruitqa.read import setup,templates
from locofields.data import load_rgb
from multitask.precision import recover
from scorecard import parents,read
from wirepath.design import FREE,FREE_CAP,WORDS,panel,spatial
from wirepath.measure import desc_id

CAP=128

def response(e,rd,p,im,method,old,v,ix,first):
    ts=templates(e,p,im,[FREE],method!='blind',WORDS,first)
    if method!='blind':
        assert old['template']==ts[0]['template'] and old['text']==ts[0]['text']
    a,=rd.run(p,ts,v,ix,method,cap=CAP)
    b=old['answer']
    same=b['tokens']==a['tokens'][:len(b['tokens'])]
    return dict(answer=a,same=same,previous=desc_id(b),desc=desc_id(a))

@torch.inference_mode()
def main():
    ids=parents()
    rr=panel(ids[0])
    assert read(ids[2])['free']==FREE and read(ids[2])['free_cap']==FREE_CAP
    before=read_jsonl(parent_file(ids[2],'read.jsonl'))
    e,rd=setup('7B',ids,WORDS)
    start=time.monotonic()
    texts={};changed=[]
    with (OUT/'long.jsonl').open('x') as f:
        for i,(r,b) in enumerate(zip(rr,before,strict=True)):
            expired()
            assert r['ticket']==b['ticket']
            im=load_rgb(r)
            p=e.prepare(im,392,taps=(16,),prompt=FREE)
            p['repair']=recover(e,p)
            assert p['repair'] is None and tensor_hash(p['pixels'])==b['meta']['native']['pixels']
            for m in (('full','ends','blind') if i==0 else ('full','ends')):
                if m=='blind':
                    ref=read(ids[2],'blind.json')['free']
                    v,ix=p['visual'][:0],torch.arange(0,device=e.device)
                else:
                    ref=b['arms']['native.'+m]['free']
                    v,ix=spatial(p['visual'],m)
                    assert tensor_hash(v)==b['arms']['native.'+m]['visual']
                out=response(e,rd,p,im,m,ref,v,ix,i==0)
                if not out['same']:changed.append([i,m])
                key=out['desc']
                texts[key]=out['answer']['raw'].strip()
                print(json.dumps(dict(ticket=r['ticket'] if m!='blind' else None,method=m,**out),
                          allow_nan=False,separators=(',',':')),file=f)
            f.flush()
            print(i+1,len(rr),rd.calls,len(changed),round(time.monotonic()-start,2),flush=True)
    from locofields.freeze import dump
    secret=[dict(code=k[:12],text=texts[k]) for k in sorted(texts)]
    save('summary.json',dict(inputs=ids,calls=rd.calls,changed=changed,free=FREE,cap=CAP,n=len(rr),
                 review=dump('review',secret)))
if __name__=='__main__':main()
