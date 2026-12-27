"""Stage-independent verification. Every comparison matches the image and real generated answer."""
from collections import Counter,defaultdict
from itertools import combinations,product
from pathlib import Path
from statistics import mean
import runpy
import numpy as np
from common import OUT,read_jsonl,parent_file,save,sha
from multitask.panel import panel
from multitask.grade import TASK,ALL,item
from scorecard import read,parents,table
from scaleclock.service import PLAN,MODES,CONFIGS,choose,lock_plan,stages
from timing import stat

def assertions(run):
    cfg=read(run,'config.json')
    assert sha(parent_file(run,'scaleclock-plan.md').read_bytes())==PLAN
    assert '2080 Ti' in cfg['hardware']['name'] and ',' not in cfg['hardware']['uuid']
    return cfg

def inspect(quality,arms,jobs):
    h=read(quality)
    by={}
    native=defaultdict(set)
    base=read_jsonl(parent_file(h['inputs'][1],'answers.jsonl'))
    rows=read_jsonl(parent_file(quality,'answers.jsonl'))
    metrics={}
    for r in rows:
        i,a,m=r['i'],r['arm'],r['mode']
        q=choose(jobs[i]['questions'],m)
        s,k=CONFIGS[a]
        assert a in arms and jobs[i]['id']==r['id']==base[i]['id']
        assert r['qid']==[v['id'] for v in q] and (i,a,m) not in by
        native[i,s].add(r['native'])
        out=r['output']
        assert out['k']==k and out['calls']==max(len(z) for z in out['tokens'])
        assert out['text']==base[i]['text'][:len(q)]
        n=s//28
        d=n//int(k**.5)
        assert r['selected']==[n*j+t for j in range(0,n,d) for t in range(0,n,d)]
        for key in ('raw','tokens'):assert out[key]==[z[key] for z in r['answers']]
        if s==392:
            ref=base[i]['arms']['mean' if k==49 else 'full']
            assert r['content']==ref['content']
            if m=='all':assert r['answers']==ref['answers']
        vals=[]
        for v,ans in zip(q,r['answers'],strict=True):
            task=TASK[v['task']]
            task=('ad.bad' if jobs[i]['status']=='abnormal' else 'ad.good') if task=='ad' else task
            vals.append(dict(qid=v['id'],task=task,**item(v,ans,h['tokens'])))
        assert vals[0]['task'].startswith('ad.')
        metrics[i,a,m]=vals
        by[i,a,m]=r
    assert len(rows)==len(by)==h['calls']==24*len(arms)*2 and all(len(z)==1 for z in native.values())
    assert all(by[i,a,'all']['content']==by[i,a,'ad']['content'] for i,a in product(range(24),arms))
    return by,metrics

def hit_table(arms,metrics):
    result=[]
    for m,a in product(MODES,arms):
        groups=[metrics[i,a,m] for i in range(24)]
        qs=sum(groups,[])
        tasks={t:(sum(z['hit'] for z in qs if z['task']==t) if any(z['task']==t for z in qs) else '') for t in ALL}
        both=[(metrics[i,a,'ad'][0],metrics[i,a,'all'][0]) for i in range(24)]
        result.append(dict(mode=m,arm=a,questions=len(qs),images=24,correct=sum(z['hit'] for z in qs),
             complete=sum(all(z['hit'] for z in g) for g in groups),valid=sum(z['valid'] for z in qs),
             limit=sum(z['limit'] for z in qs),ties=sum(z['tie'] for z in qs),**tasks,
             other=sum(z['hit'] for z in qs if not z['task'].startswith('ad.')) if m=='all' else '',
             error_normal=sum(z['valid'] and not z['hit'] for z in qs if z['task']=='ad.good'),
             changed_ad_vs_all=sum(u['resp']!=v['resp'] for u,v in both),
             max_ad_shift=max(abs(u['margin']-v['margin']) for u,v in both)))
    return result

def gains(arms,metrics):
    for m in MODES:
        for a,b in combinations(arms,2):
            p=[list(zip(metrics[i,a,m],metrics[i,b,m],strict=True)) for i in range(24)]
            assert all(x['qid']==y['qid'] for g in p for x,y in g)
            for t in (['all','ad.bad','ad.good'] if m=='ad' else ['all','other',*ALL]):
                part=[[(x,y) for x,y in g if t=='all' or t==x['task'] or t=='other' and not x['task'].startswith('ad.')] for g in p]
                part=[g for g in part if g]
                n=[(x,y) for g in part for x,y in g]
                diff=[[y['hit']-x['hit'] for x,y in g] for g in part]
                whole=[int(all(y['hit'] for x,y in g))-int(all(x['hit'] for x,y in g)) for g in part]
                yield dict(mode=m,base=a,to=b,task=t,n=len(n),images=len(part),changed=sum(x['resp']!=y['resp'] for x,y in n),
                    gain=sum(g.count(1) for g in diff),loss=sum(g.count(-1) for g in diff),
                    more=sum(sum(g)>0 for g in diff),less=sum(sum(g)<0 for g in diff),
                    mixed=sum(min(g)<0<max(g) for g in diff),whole_gain=whole.count(1),whole_loss=whole.count(-1))

def audit_time(time_id,arms,by):
    h=read(time_id)
    cfg=assertions(time_id)
    card=cfg['hardware']['uuid']
    smi=read(time_id,'occupancy.json')
    assert len(smi['samples'])==h['observed']>0
    times=[]
    for v in smi['samples']:
        state=[u.strip() for u in v['state'].split(',')]
        assert state[0]==card and not v['foreign'] and v['processes'].split(',')[0].strip()==str(smi['pid'])
        times.append(v['time'])
    assert card==h['card'] and h['arms']==arms and h['passes']==4 and h['warm']==10
    assert h['plan']==PLAN and h['n']==24
    trace=read_jsonl(parent_file(time_id,'latency.jsonl'))
    assert len(trace)==h['total'] and sum(r['ns'] for r in trace)==h['total_ns']
    logs=defaultdict(list)
    for seq,(event,u) in enumerate(zip(stages(arms),trace,strict=True)):
        phase,i,a,m=event
        assert event==(u['phase'],u['i'],u['arm'],u['mode']) and u['index']==seq
        ref=by[i,a,m]
        assert u['ns']>0 and u['ok'] and 0<u['peak_mib']<=u['reserved_mib']
        assert all(ref[k]==u[k] for k in ('id','qid','output'))
        if phase!='warm':logs[a,m].append(u)
    assert all(len(z)==96 and Counter(r['i'] for r in z)==Counter({i:4 for i in range(24)}) for z in logs.values())
    return logs,dict(observations=len(times),uuid=card,index=cfg['hardware']['index'],max_gap=max(np.diff(times)),
                    warm=len(arms)*20,measured=sum(map(len,logs.values())),all=len(trace),mismatches=0)

def aggregate(arms,by,logs):
    times=[]
    pieces=[]
    ordered={}
    pairs=[]
    for a,m in product(arms,MODES):
        data=logs[a,m]
        s,k=CONFIGS[a]
        p=[v['ns']*1e-6 for v in data]
        row=[by[i,a,m]['output'] for i in range(24)]
        lengths=[t+k for u in row for t in u['text']]
        out=[len(t) for u in row for t in u['tokens']]
        times.append(dict(mode=m,arm=a,side=s,k=k,**stat(p),peak_mib=max(v['peak_mib'] for v in data),
            reserved_mib=max(v['reserved_mib'] for v in data),requests=len(row),n_questions=len(out),
            input_rows=sum(lengths),max_in=max(lengths),padded=sum((max(v['text'])+k)*len(v['text']) for v in row),
            generated=sum(out),max_output=max(out),calls=sum(u['calls'] for u in row),
            visual_rows=sum(len(v['text'])*k for v in row),text=sum(sum(v['text']) for v in row)))
        ordered[a,m]=np.asarray([[next(v['ns'] for v in data if v['phase']==phase and v['i']==i)
                                 for phase in ('f1','r1','f2','r2')] for i in range(24)])*1e-6
        for phase in ('f1','r1','f2','r2'):
            vals=[u['ns']*1e-6 for u in data if u['phase']==phase]
            pieces.append(dict(mode=m,arm=a,phase=phase,**stat(vals)))
    for (a,m),(b,n) in combinations(ordered,2):
        if a!=b and m!=n:continue
        u,v=ordered[a,m],ordered[b,n]
        delta=v-u
        avg=delta.mean(1)
        pairs.append(dict(mode=m,base=a,next_mode=n,to=b,mean_change_ms=avg.mean(),median_change_ms=np.median(avg),
           p95_change_ms=np.percentile(v,95)-np.percentile(u,95),
           faster_images=(avg<0).sum(),faster_passes=(delta.mean(0)<0).sum(),all_passes_faster=(delta.max(1)<0).sum(),
           min_pass_ms=delta.mean(0).min(),max_pass_ms=delta.mean(0).max(),mean_ratio=v.mean()/u.mean()))
    return times,pieces,pairs

def sensitivity(by,arms,logs):
    bad={i for (i,a,m),x in by.items() if x['output']['repair']}
    assert len(bad)==2
    out=[]
    for a,m in product(arms,MODES):
        for label,ix in [('other',set(range(24))-bad),('overflow784',bad)]:
            r=[v for v in logs[a,m] if v['i'] in ix]
            assert len(r)==len(ix)*4
            n=sum(v['output']['repair'] is not None for v in r)
            assert n==len(r)*int(label=='overflow784' and CONFIGS[a][0]==784)
            out.append(dict(arm=a,mode=m,part=label,images=len(ix),reruns=n,**stat([v['ns']*1.e-6 for v in r])))
    return out

def usage(by,metrics,arms,logs):
    batch=[]
    decoded=[]
    for a in arms:
        ad=[(metrics[i,a,'ad'][0],metrics[i,a,'all'][0]) for i in range(24)]
        switch=[(x,y) for x,y in ad if x['resp']!=y['resp']]
        batch.append(dict(arm=a,changed=len(switch),single_tie=sum(x['tie'] for x,y in ad),
                          all_tie=sum(y['tie'] for x,y in ad),
                          changed_single_tie=sum(x['tie'] for x,y in switch),
                          changed_all_tie=sum(y['tie'] for x,y in switch),
                          mean_shift=mean(y['margin']-x['margin'] for x,y in ad),
                          max_abs_shift=max(abs(x['margin']-y['margin']) for x,y in ad)))
        for m in MODES:
            keys=Counter((u['output']['calls'],bool(u['output']['repair'])) for u in logs[a,m])
            for (c,f),n in sorted(keys.items()):
                group=[u for u in logs[a,m] if (u['output']['calls'],bool(u['output']['repair']))==(c,f)]
                cap=sum(any(z['limit'] for z in metrics[j,a,m]) for j in {v['i'] for v in group})
                decoded.append(dict(arm=a,mode=m,calls=c,repaired=f,images=n//4,cap_images=cap,
                           **stat([v['ns']*1.e-6 for v in group])))
    return batch,decoded

def main():
    lock_plan()
    tests=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_scaleclock.py'))
    names=[k for k in tests if k.startswith('test_')]
    for k in names:tests[k]()
    ids=parents()
    q,t,p=ids[2:5]
    assert read(q)['inputs'][:2]==ids[:2] and read(t)['inputs'][:3]==ids[:3] and read(p)['inputs'][:4]==ids[:4]
    snapshots=[read(r,'source.json') for r in (q,t,p)]
    assert all(len({v[k] for v in snapshots})==1 for k in ('scaleclock/service.py','scaleclock/overflow.py','multitask/precision.py','multitask/vqa.py','engine.py'))
    for run in (q,t,p):assertions(run)
    assert read(p,'config.json')['start']>read(t,'config.json')['start']
    arms=read(q)['arms']
    jobs=panel(ids[0],'pilot')
    by,metrics=inspect(q,arms,jobs)
    logs,obs=audit_time(t,arms,by)
    times,passes,pairs=aggregate(arms,by,logs)
    kernels=read(p)['observations']
    assert len(kernels)==len(arms)*3
    calls=[]
    for v in kernels:
        assert len(by[v['i'],v['arm'],v['mode']]['qid'])==v['b']
        assert v['calls']==by[v['i'],v['arm'],v['mode']]['output']['calls']
        calls.append(dict(arm=v['arm'],questions=v['b'],calls=v['calls'],**v['ops']))
    checks=hit_table(arms,metrics)
    table('sensitivity.csv',sensitivity(by,arms,logs))
    batch,decoded=usage(by,metrics,arms,logs)
    table('batch.csv',batch)
    table('decode.csv',decoded)
    table('quality.csv',checks)
    table('change.csv',list(gains(arms,metrics)))
    table('timing.csv',times)
    table('passes.csv',passes)
    table('pairs.csv',pairs)
    table('sdpa.csv',calls)
    table('occupancy.csv',[obs])
    grade=read(t)['inputs'][3]
    assert read(grade)['inputs'][:3]==ids[:3]
    for key in ('quality.csv','change.csv'):
        assert (OUT/key).read_bytes()==parent_file(grade,key).read_bytes()
    save('summary.json',dict(inputs=ids,tests=names,plan=PLAN,quality=checks,occupancy=obs))
if __name__=='__main__':main()
