"""NJ01, host RGB + question list through synchronized generated text, single-card serialized."""
import os,json,time
import torch
from common import expired,OUT,save,read_jsonl,parent_file
from engine import Engine
from multitask.panel import panel,rgb
from scorecard import parents,read
from timing import observe
from scaleclock.service import request,choose,PLAN,MODES,stages,lock_plan,peak,oom

def freeze(reference):
    src=read(reference,'source.json')
    now=json.loads((OUT/'source.json').read_bytes())
    for key in ('engine.py','scaleclock/service.py','scaleclock/overflow.py','multitask/precision.py','multitask/vqa.py','multitask/panel.py','multitask/release.py'):
        assert now[key]==src[key]

@torch.inference_mode()
def main():
    lock_plan()
    ids=parents()
    freeze(ids[2])
    quality=read(ids[2])
    assert quality['plan']==PLAN and quality['inputs'][:2]==ids[:2] and quality['modes']==list(MODES)
    arms=quality['arms']
    jobs=panel(ids[0],'pilot')
    gallery=[rgb(r) for r in jobs]
    assert len(jobs)==quality['n']==24
    qs={(i,m):choose(r['questions'],m) for i,r in enumerate(jobs) for m in MODES}
    expected={(v['i'],v['arm'],v['mode']):v for v in read_jsonl(parent_file(ids[2],'answers.jsonl'))}
    assert len(expected)==quality['calls']==len(jobs)*len(arms)*2
    e=Engine()
    assert e.lock==quality['lock'] and '2080 Ti' in torch.cuda.get_device_name()
    times=[]
    tic=time.monotonic()
    with observe() as obs,(OUT/'latency.jsonl').open('x') as f:
        for ix,(phase,i,a,m) in enumerate(stages(arms)):
            expired()
            src=expected[i,a,m]
            image=gallery[i]
            items=qs[i,m]
            bodies=[x['prompt'] for x in items]
            qid=[x['id'] for x in items]
            assert jobs[i]['id']==src['id'] and src['qid']==qid
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            try:
                start=time.perf_counter_ns()
                result=request(e,image,a,bodies)
                torch.cuda.synchronize()
                dt=time.perf_counter_ns()-start
            except torch.cuda.OutOfMemoryError:
                oom(i,a,m)
                raise
            ok=result==src['output']
            log=dict(index=ix,phase=phase,i=i,id=src['id'],arm=a,mode=m,qid=qid,ns=dt,ok=ok,output=result,**peak())
            print(json.dumps(log,separators=(',',':'),allow_nan=False),file=f,flush=True)
            assert ok,(i,a,m)
            times.append(dt)
            if (ix+1)%100==0:print(ix+1,phase,round(time.monotonic()-tic,3),len(obs),flush=True)
    save('summary.json',dict(inputs=ids,n=len(jobs),plan=PLAN,arms=arms,modes=MODES,
        card=os.environ['CUDA_VISIBLE_DEVICES'],lock=e.lock,warm=10,passes=4,
        total=len(times),total_ns=sum(times),observed=len(obs),**peak()))

if __name__=='__main__':
    main()
