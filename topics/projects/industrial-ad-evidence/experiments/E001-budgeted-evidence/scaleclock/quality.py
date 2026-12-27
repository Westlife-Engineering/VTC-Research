"""Independently replay all service outputs against the MF batch reader."""
import time,json,sys
import torch
from common import save,OUT,parent_file,read_jsonl,expired
from engine import Engine,tensor_hash
from multitask.vqa import template,Answer
from multitask.panel import panel,rgb
from scalespaceqa.grid import position
from scorecard import parents,read
from scaleclock.service import choose,CONFIGS,MODES,encode,generate,lock_plan,peak,oom,PLAN

def one(e,rd,image,qs,arm,anchor,smoke,mode):
    p,x,g,ts,im=encode(e,image,arm,[q['prompt'] for q in qs])
    side,k=CONFIGS[arm]
    assert torch.isfinite(p['visual']).all() and x.shape==(k,e.width)
    actual=dict(generate(e,x,g,ts),repair=p["repair"])
    standard=[template(e,p,im,q['prompt'],smoke) for q in qs]
    assert [t['template'] for t in standard]==anchor['template'][:len(ts)]
    for u,v in zip(ts,standard):
        assert all(torch.equal(u[h],v[h]) for h in ('ids','mask','pos','before','after'))
        assert torch.equal(position(u,g,side),e.assemble(u,x,g)['position_ids'][:,0])
    name='full' if k==len(p['visual']) else 'mean'
    check=(0,) if smoke and not p["repair"] else ()
    answers=rd.run(p,standard,x,g,name,check)
    assert actual['tokens']==[a['tokens'] for a in answers] and actual['raw']==[a['raw'] for a in answers]
    assert actual['calls']==max(len(a['tokens']) for a in answers)
    content=tensor_hash(x)
    if side==392:
        assert content==anchor['arms'][name]['content'] and g.tolist()==anchor['arms'][name]['selected']
        if mode=='all':assert answers==anchor['arms'][name]['answers']
    return dict(arm=arm,mode=mode,output=actual,qid=[q['id'] for q in qs],answers=answers,
                content=content,selected=g.tolist(),native=tensor_hash(p['visual']),**peak())

@torch.inference_mode()
def main():
    lock_plan()
    ids=parents()
    old=read(ids[1])
    assert old['panel']==ids[0] and old['part']=='pilot' and old['model']=='3B'
    frozen=read_jsonl(parent_file(ids[1],'answers.jsonl'))
    jobs=panel(ids[0],'pilot')
    assert len(jobs)==24 and sum(len(r['questions']) for r in jobs)==119
    assert all(r['questions'][0]['task']=='Anomaly Detection' and sum(q['task']=='Anomaly Detection' for q in r['questions'])==1 for r in jobs)
    omit=set(sys.argv[1:])
    assert omit<=set(CONFIGS)
    arms=[a for a in CONFIGS if a not in omit]
    e=Engine()
    rd=Answer(e)
    assert old['lock']==e.lock and old['tokens']==rd.ids
    diagnostic={(r["i"],r["side"]):r for r in read_jsonl(parent_file(ids[2],"trace.jsonl"))}
    tic=time.monotonic()
    with (OUT/'answers.jsonl').open('x') as f:
        for i in sorted(range(len(jobs)),key=lambda i:not bool(diagnostic[i,784]['repair'])):
            r,a=jobs[i],frozen[i]
            assert a['id']==r['id'] and a['image']==r['sha256'] and a['questions']==[q['id'] for q in r['questions']]
            image=rgb(r)
            for arm in arms:
                for mode in MODES:
                    expired()
                    torch.cuda.reset_peak_memory_stats()
                    try:
                        v=one(e,rd,image,choose(r['questions'],mode),arm,a,i==0,mode)
                    except torch.cuda.OutOfMemoryError:
                        oom(i,arm,mode)
                        raise
                    ref=diagnostic[i,CONFIGS[arm][0]]["repair"]
                    if ref:assert v["native"]==ref["digest"] and v["output"]["repair"]=={k:x for k,x in ref.items() if k!="digest"}
                    else:assert v["output"]["repair"] is None
                    print(json.dumps(dict(i=i,id=r['id'],**v),allow_nan=False),file=f,flush=True)
            print(i+1,rd.calls,round(time.monotonic()-tic,3),flush=True)
    save('summary.json',dict(inputs=ids,n=len(jobs),arms=arms,modes=MODES,tokens=rd.ids,calls=rd.calls,
                             lock=e.lock,plan=PLAN,checks=rd.checks))

if __name__=='__main__':main()
