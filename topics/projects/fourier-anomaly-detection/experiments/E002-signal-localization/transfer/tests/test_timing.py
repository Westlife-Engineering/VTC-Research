"""Synthetic CPU receipts only. No worker, data, or physical GPUs."""
from copy import deepcopy
import json

import pytest

from signalops.provenance import canonical, digest, sha, write
from transfer import timing as t


def test_rounds(tmp_path,monkeypatch):
    monkeypatch.setattr(t.stage,'ST',tmp_path)
    with pytest.raises(FileNotFoundError):
        t.rounds('A')
    for rnd in ('A0','A2'):
        write(tmp_path/rnd/'quality-accepted.json',{})
    for name in ('A','B','C'):
        rounds = ['A0','A2'] if name=='A' else [name]
        path = tmp_path/name/'decision.json'
        write(path,dict(stage=name,status='passed',rounds=rounds))
        assert t.rounds(name)==rounds
    write(tmp_path/'A1/quality-accepted.json',{})
    with pytest.raises(AssertionError):
        t.rounds('A')
    write(tmp_path/'C/decision.json',dict(stage='C',status='failed',rounds=['C']))
    with pytest.raises(AssertionError):
        t.rounds('C')


def test_select_first_in_frozen_order():
    members = {'0':dict(role='cal')}
    for i in reversed(range(9)):
        for label in (True,False):
            for suffix in ('y','x'):
                members[f'{i}{int(label)}{suffix}']=dict(
                    role='query',group=(i,label),positive=label,tiny=i==8)
    assert t.select(members)==[f'{i}{p}x' for i in range(8) for p in (0,1)]
    assert t.assign([9,8,5,3,1])==dict(N=1,H=3,M=5,L=8)
    assert t.assign([2,7])==dict(N=2,H=7,M=2,L=7)
    with pytest.raises(AssertionError):
        t.assign([])


def quality(n):
    methods=['X','Y']
    queries=[dict(uid=u,width=100,height=h,size=[50,60]) for u,h in zip('abc',(120,120,121))]
    support=[dict(uid=str(i)) for i in range(n)]
    request=dict(methods=methods,queries=queries,support=support)
    predictions=[dict(uid=k['uid'],scores=dict(X=i,Y=i+1)) for i,k in enumerate(support)]
    windows=[[5,10],[10,10,0,0,10,10,5,0.3,0.1,2,1],[20,10]]
    for i,u in enumerate('abc'):
        predictions.append(dict(uid=u,methods={
            m:dict(score=n-1+i,windows=windows,empty=False) for m in methods}))
    return request,predictions


@pytest.mark.parametrize('n',[19,21,32])
def test_threshold_order_and_gates(n):
    req,pred=quality(n)
    ids=list('abc')
    cuts,expected=t.reference(req,pred,ids)
    assert cuts==dict(X=n-1,Y=n)
    assert [expected['Y',u]['opened'] for u in ids]==[False,False,True]
    assert [expected['X',u]['opened'] for u in ids]==[False,True,True]
    assert len(expected['X','a']['windows'])==1
    with pytest.raises(AssertionError):
        t.reference(req,pred,ids[::-1])
    with pytest.raises(AssertionError):
        t.reference(req,pred[::-1],ids)


def packet():
    req,pred=quality(32)
    cuts,expected=t.reference(req,pred,list('abc'))
    panel=dict(cuts=cuts,expected=expected,queries=req['queries'],normal=1)
    lock=dict(methods=req['methods'],cards=t.assign([4]),stage='B')
    job,=t.plan(lock,{('db/cat','N'):panel})
    return job,panel


def example(job,panel):
    def call(method,u,ms):
        return deepcopy(dict(method=method,uid=u,ms=ms,peak=1024,**panel['expected'][method,u]))
    meta={}
    for m in ('X','Y'):
        meta[m]=[dict(geometry=[100,h,50,60],first=call(m,u,h),warm=[1]*5)
                 for u,h in [('a',120),('c',121)]]
    rows=[]
    for i in range(4):
        for method in ('YX' if i%2 else 'XY'):
            for uid in ('cba' if i%2 else 'abc'):
                rows.append(dict(repeat=i,**call(method,uid,i+1)))
    return dict(request=digest(job['request']),metadata=meta),rows


def audit(path,job,panel,timer,rows):
    trace=path/'measurements.jsonl'
    trace.write_bytes(b''.join(canonical(r)+b'\n' for r in rows))
    write(path/'timer.json',dict(**timer,measurements=sha(trace)))
    return t.audit(path,job['request'],panel)


def test_audit_variable_sizes_and_summary(tmp_path):
    job,panel=packet()
    out=audit(tmp_path,job,panel,*example(job,panel))
    rows=t.summary([job],{('db/cat','N'):panel},{job['task']:out})
    assert len(rows)==2
    for r in rows:
        assert (r['db'],r['arm'],r['groups'],r['normal_groups'],r['gpu'])==('db','N',3,1,4)
        assert r['first_ms']==120.5 and r['first_calls']==2 and r['warmup_calls']==10
        assert r['calls']==12 and r['p50_ms']==2.5 and r['p90_ms']==r['p95_ms']==4
        assert r['peak_bytes']==r['first_peak_bytes']==1024


@pytest.mark.parametrize('error',['warm','shape','first','window','empty','gate','score','extra','order','peak','cut'])
def test_reject_mismatch_even_with_fresh_digest(tmp_path,error):
    job,panel=packet()
    timer,rows=example(job,panel)
    item=timer['metadata']['X'][0]
    if error=='warm':
        item['warm'].pop()
    if error=='shape':
        item['geometry'][0]+=1
    if error=='first':
        item['first']['opened']=True
    if error=='window':
        rows[-1]['windows'][0][2]+=1
    if error=='empty':
        rows[3]['empty']=True
    if error=='gate':
        rows[0]['opened']=True
    if error=='score':
        rows[5]['score']+=1e-9
    if error=='extra':
        rows.append(rows[0])
    if error=='order':
        rows[6:9]=rows[6:9][::-1]
    if error=='peak':
        rows[-1]['peak']=0
    if error=='cut':
        job['request']['cuts']=dict(X=32,Y=32)
        timer['request']=digest(job['request'])
    with pytest.raises(AssertionError):
        audit(tmp_path,job,panel,timer,rows)


def test_account(tmp_path,monkeypatch):
    monkeypatch.setattr(t,'ROOT',tmp_path)
    job,_=packet()
    lock=dict(cards=t.assign([4]),files={'file':'abc'})
    folder=tmp_path/'logs/01-gpu39-01'
    source={'files':lock['files']}
    start=dict(protocol=digest(lock),stage='B',kind='timer',module='transfer.worker',
               producers=[4],scorers=[],source=source)
    write(folder/'start.json',start)
    write(tmp_path/'logs/00-gpu39-00/start.json',start)
    write(folder/'plan.json',[{k:v for k,v in job.items() if k!='request'}])
    write(folder/'gpu4.json',dict(gpu=4,pid=25,uuid='uuid',role='timer',rc=0,seconds=1800))
    ready=dict(gpu='uuid',pid=25,spawn_to_ready_ms=100)
    (folder/'gpu4.log').write_text('ready timer '+json.dumps(ready)+'\n')
    files={p.name:sha(p) for p in folder.iterdir()}
    write(folder/'finish.json',dict(status='passed',gpu_hours=.5,files=files,attempted=1,accepted=1))
    gpu=t.account(tmp_path/'B',folder.name,lock,[job])
    assert gpu['accepted_gpu_hours']==gpu['recorded_gpu_hours']==.5
    assert gpu['missing_sessions']==1
    assert gpu['sessions'][folder.name]['devices']['gpu4']['spawn_to_ready_ms']==100
    (folder/'gpu4.log').write_text('changed')
    with pytest.raises(ValueError):
        t.account(tmp_path/'B',folder.name,lock,[job])


def test_stage_replays_and_merges_a0_a2(tmp_path,monkeypatch):
    """Exercise real stage plans, variable geometry, score files and sealing across two rounds."""
    import pandas as pd

    monkeypatch.setattr(t.stage,'ST',tmp_path)
    roster,frames,parents={},{},{}
    req,rows=quality(19)
    for c in range(12):
        for k in req['support']+req['queries']:
            uid=f'{c}/{k["uid"]}'
            role='cal' if k in req['support'] else 'query'
            roster[uid]=dict(uid=uid,fold='A',db='db',category=str(c),group=uid,role=role,
                             positive=k['uid']=='a',width=100,height=120)
            frames[uid]=dict(uid=uid,width=100,height=k.get('height',120),effective=uid,
                             arms={a:dict(size=[50,60]) for a in t.ARMS})
    monkeypatch.setattr(t.stage,'data',lambda:(roster,frames))
    monkeypatch.setattr(t.stage,'validate',lambda r:digest(t.read(tmp_path/r/'lock.json')))
    monkeypatch.setattr(t.stage,'verify_jobs',lambda jobs,kind:{j['task']:'ok' for j in jobs})
    monkeypatch.setattr(t,'active',lambda j:tmp_path/j['task'])
    for rnd,m in [('A0','X'),('A2','Y')]:
        base=tmp_path/rnd
        lock=dict(stage=rnd,fold='A',packs=[[m]],files={})
        jobs=t.stage.plan(lock,roster,frames,'quality')
        write(base/'lock.json',lock)
        write(base/'quality.json',jobs)
        write(base/'frozen.json',{'quality.json':sha(base/'quality.json')})
        write(base/'quality-accepted.json',dict(protocol=digest(lock),receipts={j['task']:'ok' for j in jobs}))
        levels=[]
        for job in jobs:
            request=job['request']
            path=t.active(job)
            write(path/'request.json',request)
            batch=[]
            for key in request['support']+request['queries']:
                r=next(r for r in rows if r['uid']==key['uid'].split('/')[1])
                role='methods' if 'methods' in r else 'scores'
                batch.append(dict(uid=key['uid'],failed=False,effective=key['effective'],**{role:{m:r[role][m]}}))
            (path/'pred.jsonl').write_bytes(b''.join(canonical(r)+b'\n' for r in batch))
            write(path/'seal.json',dict(request=digest(request),files={'pred.jsonl':sha(path/'pred.jsonl')}))
            levels.append(dict(db='db',category=job['cat'].split('/')[1],arm=job['arm'],method=m,
                               threshold=18 if m=='X' else 19))
        (base/'attempt').mkdir()
        table=base/'attempt/classes.pkl'
        pd.DataFrame(levels).to_pickle(table)
        write(base/'score-accepted.json',dict(attempt='attempt',protocol=digest(lock),
              receipt=sha(base/'quality-accepted.json'),files={'classes':sha(table)}))
        parents[rnd]=sha(base/'score-accepted.json')
    decision=dict(stage='A',rounds=['A0','A2'],status='passed',methods=['X','Y'],attempt='accepted',
                  code={},parents=parents)
    write(tmp_path/'A/decision.json',decision)
    write(tmp_path/'A/accepted/verified.json',decision)
    before=t.sources('A')
    methods,panels=t.quality('A',before['parents'])
    assert methods==decision['methods'] and len(panels)==48
    jobs=t.plan(dict(**before,methods=methods,cards=t.assign([4,5])),panels)
    assert all(j['request']['cuts']==dict(X=18,Y=19) for j in jobs)
    assert len(jobs)==48 and all(j['methods']==methods for j in jobs)
    jobs=t.stage.get_jobs('A2','quality')
    jobs[0]['request']['queries'].reverse()
    write(tmp_path/'A2/quality.json',jobs)
    with pytest.raises(AssertionError):
        t.quality('A',before['parents'])
