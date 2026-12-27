"""NS01. Matched 11-row batches. Last independent prompt fixes the NO01 padded shape."""
import json,sys,time
import torch
from attentionqa.decode import access
from attentionqa.mass import representation
from common import OUT,parent_file,read_jsonl,save,expired
from engine import tensor_hash
from fruitqa.design import images,WORDS,qa
from fruitqa.read import setup,templates,infer,LIMIT
from linguaqa.design import form,prompts,ARMS
from locofields.data import load_rgb
from multitask.precision import recover
from scorecard import parents,read

def evaluate(e,rd,p,im,letter,first):
    ts=templates(e,p,im,form(letter),True,WORDS,first)
    pre,={x['prefix'] for x in ts}
    assert max(x['text'] for x in ts)==ts[-1]['text']==78
    out={}
    for name in ARMS:
        v,ix=representation(p['visual'],name)
        if name in ('full','mean'):
            out[name]=infer(rd,p,ts,v,ix,name,first)
        else:
            with access(e,name,pre,len(ix)) as calls:
                out[name]=infer(rd,p,ts,v,ix,name,False)
            assert len(calls)==max(len(q['tokens']) for q in out[name]['answers'])
            out[name]['calls']=calls
            assert all(out[name][k]==out['mean'][k] for k in ['content','selected','templates','text'])
    if first:
        text=templates(e,p,None,form(letter),False,WORDS,True)
        save('blind'+letter+'.json',infer(rd,p,text,v[:0],ix[:0],'blind',False))
    return out

@torch.inference_mode()
def main():
    model,=sys.argv[1:]
    ids=parents()
    design,raw,mass=ids[:3]
    hdr=read(design)
    panel=hdr['panel']
    assert hdr['questions']==prompts() and hdr['arms']==list(ARMS)
    assert read(raw)['panel']==read(mass)['panel']==panel and read(mass)['inputs'][0]==raw
    assert read(raw)['model']==read(mass)['model']==model
    rows=images(panel)
    old=read_jsonl(parent_file(raw,'read.jsonl'))
    rec=read_jsonl(parent_file(mass,'mass.jsonl'))
    e,rd=setup(model,ids,WORDS,index=3)
    assert rd.ids==read(raw)['tokens']==read(mass)['tokens']
    begin=time.monotonic()
    with (OUT/'read.jsonl').open('x') as f:
        for i,(r,x,y) in enumerate(zip(rows,old,rec,strict=True)):
            expired()
            assert r['ticket']==x['ticket']==y['ticket'] and r['sha256']==x['sha256']
            im=load_rgb(r)
            p=e.prepare(im,392,taps=(16,),prompt=form('A')[0])
            p['repair']=recover(e,p)
            meta=dict(native=tensor_hash(p['visual']),pixels=tensor_hash(p['pixels']),repair=p['repair'])
            assert meta==x['meta']['392']
            z={s:evaluate(e,rd,p,im,s,not i) for s in 'AB'}
            same=0
            for k in ARMS:
                prior=(x if k=='full' else y)['arms'][k]
                for s in 'AB':
                    a=z[s][k]
                    assert a['content']==prior['content'] and a['selected']==prior['selected']
                    assert a['templates'][-1]==prior['templates'][8]
                assert z['A'][k]['templates'][:5]==prior['templates'][:5]
                same+=sum(a==b for a,b in zip(z['A'][k]['answers'][:5],prior['answers'][:5],strict=True))
            print(json.dumps(dict(ticket=r['ticket'],meta=meta,arms=z,same=same),allow_nan=False,
                             separators=(',',':')),file=f,flush=True)
            print(i+1,len(rows),rd.calls,same,round(time.monotonic()-begin,1),flush=True)
    save('summary.json',dict(inputs=ids,panel=panel,model=model,n=len(rows),calls=rd.calls,checks=rd.checks,
          words=WORDS,tokens=rd.ids,questions=prompts(),arms=ARMS,cap=LIMIT,
          peak=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]))
if __name__=='__main__':main()
