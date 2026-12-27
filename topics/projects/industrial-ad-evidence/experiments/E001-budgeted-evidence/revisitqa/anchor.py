"""MK02. One pass with a fixed 98-row pair partition, on the MF01 7B panel."""
import time,json
import torch
from common import expired,OUT,read_jsonl,parent_file,save
from engine import tensor_hash
from multitask.read import Sharded,template,prepare,selectors,variants,Answer,panel
from scorecard import parents,read


def paired(v,z):
    ids,tiles,grid,older,_=selectors(z)
    vertical=(grid//28+grid%14//2)%2==1
    parts=torch.where(vertical[:,None],tiles[:,[0,2,1,3]],tiles).reshape(98,2)
    assert torch.equal(parts.flatten().sort().values,ids)
    pick=parts.gather(1,z[parts].argmax(1,keepdim=True)).flatten().sort().values
    assert torch.isin(older,pick).all()
    anchors,order=parts[:,0].sort()
    assert torch.isin(grid,anchors).all()
    yield 'mean2',v[parts[order]].float().mean(1).half(),anchors
    yield 'local2',v[pick],pick


@torch.inference_mode()
def main():
    sources=read(parents()[0])['inputs'][:-1]
    e=Sharded(read(parents()[1])['source'])
    rd=Answer(e)
    counter=questions=0
    tic=time.monotonic()
    checked=[]
    with (OUT/'answers.jsonl').open('x') as f:
        for src in sources:
            old=read(src)
            assert old['model']=='7B' and old['tokens']==rd.ids and old['lock']==e.lock
            samples=panel(old['panel'],old['part'],old['sources'])
            raw=read_jsonl(parent_file(src,'answers.jsonl'))
            for j,(r,d) in enumerate(zip(samples,raw,strict=True)):
                expired()
                assert d['id']==r['id'] and d['questions']==[q['id'] for q in r['questions']]
                im,p,n,z=prepare(e,r)
                v=p['visual']
                assert tensor_hash(v)==d['visual'] and tensor_hash(n['visual'])==d['refvis']
                assert z.tolist()==d['values']
                ts=[template(e,p,im,q['prompt'],j==0) for q in r['questions']]
                assert [t['template'] for t in ts]==d['template']
                assert [t['text'] for t in ts]==d['text']
                if j==0:
                    for key,a,b in variants(v,n['visual'],z):
                        if key not in ('mean','local','full'):
                            continue
                        prior=d['arms'][key]
                        out=rd.run(p,ts,a,b,key,(0,len(ts)-1) if key=='full' else ())
                        assert a.shape[0]==len(prior['selected']) and b.tolist()==prior['selected']
                        assert prior['content']==tensor_hash(a) and prior['answers']==out
                        checked.append([src,key])
                record=dict(id=r['id'],visual=d['visual'],refvis=d['refvis'],template=d['template'],
                          questions=d['questions'],text=d['text'],arms={})
                for key,a,b in paired(v,z):
                    assert len(b)==98 and (b[1:]>b[:-1]).all()
                    record['arms'][key]=dict(selected=b.tolist(),content=tensor_hash(a),
                        answers=rd.run(p,ts,a,b,key,(0,len(ts)-1) if j==0 else ()))
                print(json.dumps(record,allow_nan=False),file=f,flush=True)
                counter+=1
                questions+=len(ts)
                if j==0 or counter%16==0:
                    print(old['part'],counter,questions,round(time.monotonic()-tic,2),flush=True)
    assert counter==144 and questions==712
    save('summary.json',dict(inputs=parents(),records=sources,model='7B',lock=e.lock,tokens=rd.ids,
        n=counter,questions=questions,checks=rd.checks,full_replays=checked,calls=rd.calls,
        peak=[int(torch.cuda.max_memory_allocated(i)) for i in range(torch.cuda.device_count())]))


if __name__=='__main__':
    main()
